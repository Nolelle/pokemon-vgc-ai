"""Matched V4/V5 league campaign. Resume by repeating the original command."""

import argparse
import hashlib
import json
from pathlib import Path
import random
import time

import torch

from offline.arena_v51 import arena
from offline.evaluate_md_waves import CHAMP, digest
from selfplay.train_v53 import update, probe, spec
from selfplay.v5_rollouts import pools, roster, readiness
from selfplay.v5_league_rollout import collect
from vgc.rl.rust_policy import load_rust_policy
from vgc.rl.v5_campaign import CampaignPolicy

ROOT = Path("runs/v5_campaign")
TOTAL = 1_000_000
SEED = 12195000
ARMS = ("v4", "v5")
STOPS = (256, 8192, *range(10000, TOTAL + 1, 10000))
MIX = (
    "self",
    "recent",
    "self",
    "champion",
    "historical",
    "recent",
    "self",
    "historical",
    "recent",
    "self",
)


def schedule():
    count = 0
    i = 0
    while count < TOTAL:
        batch = 256 if count < 8192 else 208 if count == 8192 else 200
        count += batch
        yield i, count, batch
        i += 1


def opponent_at(i, previous):
    kind = MIX[i % 10]
    if kind == "self":
        return kind, None
    if kind == "champion":
        return kind, 0
    snapshots = [s for s in STOPS if s <= previous]
    if not snapshots:
        raise ValueError("Missing initial snapshot")
    if kind == "recent":
        return kind, snapshots[-1]
    return kind, random.Random(SEED + i).choice(snapshots[:-1] or snapshots)


def config(data, path, device):
    c = spec(data, device)
    for p in (
        "selfplay/train_v5_campaign.py",
        "selfplay/v5_league_rollout.py",
        "src/vgc/rl/v5_campaign.py",
        "src/vgc/rl/order_policy.py",
        "offline/arena_v51.py",
        "offline/arena_v5_direct.py",
    ):
        c["source"][p] = digest(Path(p))
    c.update(
        seed=SEED, total=TOTAL, batch="256 to 8192, 208 then 200", meta=digest(path), mix=list(MIX)
    )
    return c


def make(arm, device):
    torch.manual_seed(SEED)
    return CampaignPolicy(load_rust_policy(CHAMP), arm).to(device).eval()


def atomic(obj, path):
    tmp = path.with_suffix(".tmp")
    torch.save(obj, tmp)
    tmp.replace(path)


def snapshot(root, arm, n, c, device):
    model = make(arm, device)
    if n:
        state = torch.load(root / arm / f"policy_{n}.pt", weights_only=True, map_location="cpu")
        if (state["arm"], state["games"], state["config"]) != (arm, n, c):
            raise ValueError("Opponent identity mismatch")
        model.load_state_dict(state["model"])
    return model.requires_grad_(False)


def restore(folder, arm, c, device):
    model = make(arm, device)
    opt = torch.optim.AdamW(
        [
            dict(params=model.base.parameters(), lr=1e-5),
            dict(
                params=[p for k, p in model.named_parameters() if not k.startswith("base.")],
                lr=5e-4,
            ),
        ]
    )
    history = []
    path = folder / "latest.pt"
    if path.exists():
        state = torch.load(path, weights_only=True, map_location="cpu")
        if (state["config"], state["arm"]) != (c, arm):
            raise ValueError("Resume configuration mismatch")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        for (i, n, b), row in zip(schedule(), history):
            if (row["seed"], row["games"], row["kind"], row["snapshot"]) != (
                SEED + i,
                n,
                *opponent_at(i, n - b),
            ):
                raise ValueError("Corrupt league schedule")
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
        kind, version = opponent_at(i, n - b)
        if version is not None and version != cached:
            frozen = snapshot(root, arm, version, c, device)
            cached = version
        r, pv = collect(
            model, train, b, SEED + i, device, opponent=frozen if version is not None else None
        )
        if len(pv["obs"]) != b * (2 if version is None else 1):
            raise ValueError("Wrong learner preview count")
        x = r["obs"][:32].to(device)
        if i == 0:
            torch.testing.assert_close(
                probe(model, x), probe(model.base, x[:, :1208]), rtol=1e-4, atol=2e-4
            )
        stats = update(model, opt, "v53" if arm == "v5" else "v4", r, pv, SEED + i, device)
        if i == 0:
            stats["initial"] = hashlib.sha256(
                r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
            ).hexdigest()
        stats.update(
            games=n,
            seed=SEED + i,
            kind=kind,
            snapshot=version,
            seconds=time.monotonic() - start,
            learner_score=float((pv["target"].mean() + 1) / 2),
        )
        h.append(stats)
        if n == stop or (i + 1) % 10 == 0:
            state = dict(arm=arm, config=c, games=n, model=model.state_dict())
            if n in STOPS:
                atomic(state, folder / f"policy_{n}.pt")
            atomic(dict(**state, optimizer=opt.state_dict(), history=h), folder / "latest.pt")
            (folder / "metrics.json").write_text(json.dumps(h))
            if n == stop:
                restored = snapshot(root, arm, n, c, device)
                torch.testing.assert_close(probe(restored, x), probe(model, x))
                del restored
        print(arm, n, kind, version, round(stats["seconds"], 2), flush=True)
    return h


def evaluate(root, n, c):
    path = root / f"eval_{n}.json"
    if path.exists():
        if json.loads(path.read_text())["config"] != c:
            raise ValueError("Mismatched evaluation")
        return
    players = {arm: snapshot(root, arm, n, c, "cpu") for arm in ARMS}
    players["champion"] = make("v4", "cpu")
    pairs = 64 if n == 8192 else 2500 if n % 500000 == 0 else 512
    out = dict(config=c, games=n, comparisons={})
    for a, b in [("v5", "v4"), ("v5", "champion"), ("v4", "champion")]:
        result = arena([players[a], players[b]], pairs=pairs, seed=12210000 + n // 1000)
        out["comparisons"][f"{a}_vs_{b}"] = result
        print("evaluation", n, a, b, result["score"], result["approx_ci95"], flush=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(out, allow_nan=False))
    tmp.replace(path)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--until", type=int, choices=STOPS, default=TOTAL)
    p.add_argument("--device", choices=["cpu", "mps"], default="mps")
    args = p.parse_args()
    torch.set_num_threads(1)
    readiness()
    data = pools()
    path = args.root / "meta.json"
    data["train"] = json.loads(path.read_text())["train"]
    if not data["train"] or {roster(t) for t, _ in data["train"]} & {
        roster(t) for t, _ in data["test"]
    }:
        raise ValueError("Invalid training pool")
    c = config(data, path, args.device)
    for stop in STOPS:
        if stop > args.until:
            break
        hs = [run(args.root, arm, c, data["train"], args.device, stop) for arm in ARMS]
        if hs[0][0]["initial"] != hs[1][0]["initial"]:
            raise ValueError("Initial behavior differs")
        if stop == 8192 or stop % 100000 == 0:
            evaluate(args.root, stop, c)
        print("matched", stop, flush=True)


if __name__ == "__main__":
    main()
