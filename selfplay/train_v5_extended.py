"""Matched Mac campaign. Run with caffeinate -i .venv/bin/python -m selfplay.train_v5_extended."""

import argparse
import fcntl
import hashlib
import json
import random
import shutil
import subprocess
import sys
import time
from pathlib import Path
from unittest.mock import patch

import torch
from offline.arena_v51 import arena
from offline.evaluate_md_waves import CHAMP, digest
from selfplay.train_v5_campaign import (
    config,
    atomic,
    MIX,
    update,
    probe,
    collect,
    readiness,
    pools,
    roster,
)
from selfplay.train_v5_history_rate import optimizer, CONTROL, LR
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.rust_policy import load_rust_policy

ROOT = Path("runs/v5_extended")
TOTAL = 1_500_000
SEEDS = (12600000, 12700000)
STOPS = (256, 8192, *range(20000, TOTAL + 1, 20000))
SCALES = {"A": None, "B": 1.0, "C": 0.1, "D": 0.0}
MATCHES = ("CB", "DB", "CD", "CA", "BA", "DA")
STAGES = (256, 8192, 100000, 500000, 1000000, TOTAL)


def schedule():
    count = i = 0
    while count < TOTAL:
        batch = 256 if count < 8192 else 208 if count == 8192 else 200
        count += batch
        yield i, count, batch
        i += 1


def opponent_at(i, previous, seed):
    kind = MIX[i % len(MIX)]
    if kind == "self":
        return kind, None
    if kind == "champion":
        return kind, 0
    versions = [n for n in STOPS if n <= previous]
    return kind, versions[-1] if kind == "recent" else random.Random(seed + i).choice(
        versions[:-1] or versions
    )


def scale_moves(module, args):
    x = args[0]
    width = 2 * module.out_features
    return (torch.cat((x[..., :width] * module.move_scale, x[..., width:]), dim=-1),)


def make(arm, device, seed):
    torch.manual_seed(seed)
    model = CampaignPolicy(load_rust_policy(CHAMP), "v4" if arm == "A" else "v5")
    if arm in ("C", "D"):
        model.history_proj.move_scale = SCALES[arm]
        model.history_proj.register_forward_pre_hook(scale_moves)
    return model.to(device).eval()


def snapshot(root, arm, n, c, device):
    model = make(arm, device, c["seed"])
    if n:
        state = torch.load(root / arm / f"policy_{n}.pt", map_location="cpu", weights_only=True)
        if (state["arm"], state["games"], state["config"]) != (arm, n, c):
            raise ValueError("Wrong snapshot")
        model.load_state_dict(state["model"])
    return model.requires_grad_(False)


def settings(seed):
    path = CONTROL / "meta.json"
    data = pools()
    data["train"] = json.loads(path.read_text())["train"]
    base = Path("data/selfplay/md_evaluation_20261211")
    for name in ("expanded", "final"):
        data[name] = [
            ((base / r["file"]).read_text().strip(), 1)
            for r in json.loads((base / f"{name}_manifest.json").read_text())
        ]
    known = set()
    for name, teams in data.items():
        ids = {roster(t) for t, _ in teams}
        if ids & known or (name in ("expanded", "final") and len(ids) != 48):
            raise ValueError("Roster split invalid")
        known.update(ids)
    c = config(data, path, "mps")
    c.update(seed=seed, total=TOTAL, scales=SCALES, history_lr=LR, stops=list(STOPS))
    for p in (Path(__file__), Path("selfplay/train_v5_history_rate.py")):
        c["source"][p.name] = digest(p)
    return c, data


def restore(folder, arm, c, device):
    model = make(arm, device, c["seed"])
    opt = optimizer(model)
    history = []
    path = folder / "latest.pt"
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["config"], state["arm"]) != (c, arm):
            raise ValueError("Wrong rate experiment")
        history = state["history"]
        if not history or history[-1]["games"] != state["games"]:
            raise ValueError("Inconsistent game count")
        for (i, n, b), row in zip(schedule(), history):
            if (row["seed"], row["games"], row["kind"], row["snapshot"], row["steps"]) != (
                c["seed"] + i,
                n,
                *opponent_at(i, n - b, c["seed"]),
                8,
            ):
                raise ValueError("League schedule mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        if [g["lr"] for g in opt.param_groups] != [1e-5, 5e-4, LR]:
            raise ValueError("Wrong restored learning rates")
    return model, opt, history


def run(root, arm, c, train, device, stop):
    folder = root / arm
    folder.mkdir(parents=True, exist_ok=True)
    model, opt, h = restore(folder, arm, c, device)
    cached = None
    frozen = None
    for i, n, b in schedule():
        if n > stop:
            break
        if i < len(h):
            continue
        start = time.monotonic()
        kind, version = opponent_at(i, n - b, c["seed"])
        if version is not None and version != cached:
            frozen = snapshot(root, arm, version, c, device)
            cached = version
        r, pv = collect(
            model, train, b, c["seed"] + i, device, opponent=frozen if version is not None else None
        )
        if len(pv["obs"]) != b * (2 if version is None else 1):
            raise ValueError("Wrong learner preview count")
        x = r["obs"][:32].to(device)
        if i == 0:
            torch.testing.assert_close(
                probe(model, x), probe(model.base, x[:, :1208]), rtol=1e-4, atol=2e-4
            )
        stats = update(model, opt, "v53" if arm != "A" else "v4", r, pv, c["seed"] + i, device)
        if i == 0:
            stats["initial"] = hashlib.sha256(
                r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
            ).hexdigest()
        stats.update(
            games=n,
            seed=c["seed"] + i,
            kind=kind,
            snapshot=version,
            seconds=time.monotonic() - start,
            learner_score=float((pv["target"].mean() + 1) / 2),
        )
        h.append(stats)
        if n in STOPS or (i + 1) % 10 == 0:
            if shutil.disk_usage(folder).free < 5 * 2**30:
                raise RuntimeError("Low disk space")
            state = dict(arm=arm, config=c, games=n, model=model.state_dict())
            if n in STOPS:
                atomic(state, folder / f"policy_{n}.pt")
            atomic(dict(**state, optimizer=opt.state_dict(), history=h), folder / "latest.pt")
            save_json(folder / "metrics.json", h)
            if n == stop:
                restored = snapshot(root, arm, n, c, device)
                torch.testing.assert_close(probe(restored, x), probe(model, x))
                del restored
        print(c["seed"], arm, n, kind, version, round(stats["seconds"], 2), flush=True)
    return h


def save_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, allow_nan=False))
    tmp.replace(path)


def evaluate(root, n, c, data):
    label = "final" if n == TOTAL else "expanded" if n >= 500000 else "test"
    players = {a: snapshot(root, a, n, c, "cpu") for a in SCALES}
    schedule_ref = None
    for match in MATCHES:
        p = root / f"eval_{n}_{match}.json"
        if not p.exists():
            with patch("offline.arena_v51.pools", return_value={"test": data[label]}):
                result = arena(
                    [players[a] for a in match],
                    pairs=2500 if n == TOTAL else 1024,
                    seed=c["seed"] + 50000 + n // 100,
                    batch=64,
                )
            result.pop("manifest")
            save_json(p, dict(config=c, pool=label, match=match, games=n, result=result))
        entry = json.loads(p.read_text())
        if (entry["config"], entry["pool"], entry["match"], entry["games"]) != (c, label, match, n):
            raise ValueError("Wrong evaluation")
        result = entry["result"]
        draw = [(r["teams"], r["preview"], r["simulator_seed"]) for r in result["results"]]
        if schedule_ref is not None and schedule_ref != draw:
            raise ValueError("Unpaired evaluation")
        schedule_ref = draw
        print(n, c["seed"], match, result["score"], result["approx_ci95"], flush=True)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--until", type=int, choices=STAGES, default=TOTAL)
    parser.add_argument("--worker", choices=SCALES)
    parser.add_argument("--seed", type=int, choices=SEEDS)
    args = parser.parse_args()
    torch.set_num_threads(1)
    readiness()
    ROOT.mkdir(exist_ok=True)
    if args.worker:
        c, data = settings(args.seed)
        root = ROOT / str(args.seed)
        if json.loads((root / "plan.json").read_text()) != c:
            raise ValueError("Campaign changed")
        run(root, args.worker, c, data["train"], "mps", args.until)
        return
    with (ROOT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for n in STAGES:
            if n > args.until:
                break
            for seed in SEEDS:
                root = ROOT / str(seed)
                root.mkdir(exist_ok=True)
                c, data = settings(seed)
                plan = root / "plan.json"
                if not plan.exists():
                    save_json(plan, c)
                if json.loads(plan.read_text()) != c:
                    raise ValueError("Campaign changed")
                done = root / f"complete_{n}.json"
                if done.exists():
                    continue
                histories = []
                for pair in ("BC", "AD"):
                    jobs = [
                        subprocess.Popen(
                            [
                                sys.executable,
                                "-m",
                                "selfplay.train_v5_extended",
                                "--worker",
                                arm,
                                "--seed",
                                str(seed),
                                "--until",
                                str(n),
                            ],
                            pass_fds=(lock.fileno(),),
                        )
                        for arm in pair
                    ]
                    if any([j.wait() for j in jobs]):
                        raise RuntimeError("Training failed")
                    for arm in pair:
                        h = json.loads((root / arm / "metrics.json").read_text())
                        if h[-1]["games"] != n:
                            raise ValueError("Wrong milestone")
                        histories.append(
                            (
                                h[0]["initial"],
                                [
                                    (r["seed"], r["games"], r["kind"], r["snapshot"], r["steps"])
                                    for r in h
                                ],
                            )
                        )
                if any(h != histories[0] for h in histories):
                    raise ValueError("Unmatched campaign")
                if n >= 100000:
                    evaluate(root, n, c, data)
                save_json(done, dict(seed=seed, games=n, initial=histories[0][0]))
                print("verified", seed, n, flush=True)


if __name__ == "__main__":
    main()
