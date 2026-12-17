"""Matched continuation from V5 C. Run as a module on the Mac."""

import argparse
import fcntl
import hashlib
import json
from pathlib import Path
import random
import shutil
import subprocess
import sys
import time
from unittest.mock import patch

import torch
from torch import nn
from selfplay import train_v5_extended as base

OUT = Path("runs/v5c_depth")
N = 500
PARENT_BATCHES = sum(1 for _ in base.schedule())
BATCH = 200
DEPTHS = (6, 8)


def extend(model, opt, seed):
    """Insert identity pre-norm residual blocks, keeping existing Adam moments."""
    encoder = model.base.board
    assert encoder.num_layers == len(encoder.layers) == 6
    torch.manual_seed(seed)
    new = []
    for _ in range(2):
        block = nn.TransformerEncoderLayer(
            256, 4, 768, dropout=0.0, batch_first=True, norm_first=True
        )
        for projection in (block.self_attn.out_proj, block.linear2):
            nn.init.zeros_(projection.weight)
            nn.init.zeros_(projection.bias)
        block.to(next(model.parameters()).device).eval()
        encoder.layers.append(block)
        new.extend(block.parameters())
    encoder.num_layers = model.base.layers = len(encoder.layers)
    if opt is not None:
        opt.add_param_group(dict(params=new, lr=opt.param_groups[0]["lr"]))


def setup(seed):
    c, data = base.settings(seed)
    src = base.ROOT / str(seed)
    if json.loads((src / "plan.json").read_text()) != c:
        raise ValueError("Parent drift")
    plan = dict(
        parent=c,
        source=base.digest(Path(__file__)),
        latest=base.digest(src / "C/latest.pt"),
        snapshots={str(n): base.digest(src / "C" / f"policy_{n}.pt") for n in base.STOPS},
    )
    return src, plan, data


def load(seed, depth, plan, device):
    src = base.ROOT / str(seed)
    model, opt, h = base.restore(src / "C", "C", plan["parent"], device)
    assert len(h) == PARENT_BATCHES and h[-1]["games"] == base.TOTAL
    if depth == 8:
        extend(model, opt, seed + 16000)
    path = OUT / str(seed) / str(depth) / "latest.pt"
    history = []
    if path.exists():
        state = torch.load(path, map_location="cpu", weights_only=True)
        if (state["plan"], state["depth"]) != (plan, depth):
            raise ValueError("Wrong continuation")
        model.load_state_dict(state["model"])
        opt.load_state_dict(state["optimizer"])
        history = state["history"]
        for i, r in enumerate(history):
            assert (
                r["seed"] == seed + PARENT_BATCHES + i
                and r["opponent"] == opponent(seed, i)
                and r["steps"] == 8
            )
    return model, opt, history


def opponent(seed, i):
    role = base.MIX[i % 10]
    if role == "self":
        return None
    if role == "recent":
        return base.TOTAL
    if role == "champion":
        return 0
    return random.Random(seed + PARENT_BATCHES + i).choice(base.STOPS[:-1])


def train(seed, depth, stop):
    src, plan, data = setup(seed)
    folder = OUT / str(seed) / str(depth)
    folder.mkdir(exist_ok=True)
    device = "mps"
    model, opt, h = load(seed, depth, plan, device)
    print(seed, depth, sum(p.numel() for p in model.parameters()), flush=True)
    for i in range(len(h), stop):
        start = time.monotonic()
        rng = seed + PARENT_BATCHES + i
        version = opponent(seed, i)
        frozen = (
            None if version is None else base.snapshot(src, "C", version, plan["parent"], device)
        )
        r, pv = base.collect(model, data["train"], BATCH, rng, device, opponent=frozen)
        assert len(pv["obs"]) == BATCH * (2 if version is None else 1)
        x = r["obs"][:64].to(device)
        if i == 0:
            parent = base.snapshot(src, "C", base.TOTAL, plan["parent"], device)
            torch.testing.assert_close(base.probe(model, x), base.probe(parent, x))
            del parent
        stats = base.update(model, opt, "v53", r, pv, rng, device)
        if i == 0:
            stats["initial"] = hashlib.sha256(
                r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
            ).hexdigest()
        stats.update(
            seed=rng, opponent=version, seconds=time.monotonic() - start, games=(i + 1) * BATCH
        )
        h.append(stats)
        if len(h) % 20 == 0 or len(h) == stop:
            if shutil.disk_usage(folder).free < 5 * 2**30:
                raise RuntimeError("Low disk space")
            base.atomic(
                dict(
                    plan=plan,
                    depth=depth,
                    model=model.state_dict(),
                    optimizer=opt.state_dict(),
                    history=h,
                ),
                folder / "latest.pt",
            )
            base.save_json(folder / "metrics.json", h)
            print(seed, depth, len(h) * BATCH, stats["kl"], flush=True)


def evaluate(seed, plan, data):
    root = OUT / str(seed)
    players = {
        "parent": base.snapshot(base.ROOT / str(seed), "C", base.TOTAL, plan["parent"], "cpu")
    }
    for depth in DEPTHS:
        model, _, h = load(seed, depth, plan, "cpu")
        assert len(h) == N
        players[str(depth)] = model
    reference = None
    for a, b in (("8", "6"), ("8", "parent"), ("6", "parent")):
        path = root / f"{a}_vs_{b}.json"
        if not path.exists():
            with patch("offline.arena_v51.pools", return_value={"test": data["expanded"]}):
                result = base.arena(
                    [players[a], players[b]], pairs=2500, seed=seed + 89000, batch=64
                )
            result.pop("manifest")
            base.save_json(path, dict(plan=plan, pool="expanded", match=[a, b], result=result))
        entry = json.loads(path.read_text())
        assert entry["plan"] == plan and entry["match"] == [a, b]
        r = entry["result"]
        schedule = [(x["teams"], x["preview"], x["simulator_seed"]) for x in r["results"]]
        assert len(schedule) == 2500 and (reference is None or reference == schedule)
        reference = schedule
        print(seed, a, b, r["score"], r["approx_ci95"], flush=True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, choices=DEPTHS)
    p.add_argument("--seed", type=int, choices=base.SEEDS)
    p.add_argument("--stop", type=int, choices=(1, N), default=N)
    args = p.parse_args()
    torch.set_num_threads(1)
    base.readiness()
    if args.worker:
        train(args.seed, args.worker, args.stop)
        return
    OUT.mkdir(exist_ok=True)
    with (OUT / "lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for seed in base.SEEDS:
            root = OUT / str(seed)
            root.mkdir(exist_ok=True)
            _, plan, data = setup(seed)
            for stop in (1, N):
                jobs = [
                    subprocess.Popen(
                        [
                            sys.executable,
                            "-m",
                            "selfplay.train_v5c_depth",
                            "--seed",
                            str(seed),
                            "--worker",
                            str(d),
                            "--stop",
                            str(stop),
                        ],
                        pass_fds=(lock.fileno(),),
                    )
                    for d in DEPTHS
                ]
                if any([j.wait() for j in jobs]):
                    raise RuntimeError("Continuation worker failed")
                histories = [
                    json.loads((root / str(d) / "metrics.json").read_text()) for d in DEPTHS
                ]
                assert histories[0][0]["initial"] == histories[1][0]["initial"]
                print("verified start", seed, flush=True)
                if args.stop == 1:
                    break
            if args.stop == N:
                evaluate(seed, plan, data)


if __name__ == "__main__":
    main()
