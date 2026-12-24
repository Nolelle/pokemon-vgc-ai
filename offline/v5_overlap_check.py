"""Does playing each batch with weights one update old hurt learning?

Trains matched arms from the champion: `sync` waits for the current weights before playing,
`overlap` plays the next batch while the GPU updates. Both use the same seeds, opponents and
eight updates per 200 games. A direct match on the development rosters then compares them.
The final evaluation pool is never opened.

`--scratch` starts from random weights at one higher learning rate. Learning is fast there, so a
cost of stale games shows up in far fewer games than when fine-tuning the champion.
"""

from __future__ import annotations

import argparse
import json
import random
import time
from pathlib import Path
from unittest.mock import patch

import torch

from offline.arena_v51 import arena
from offline.bench_v5_training import META, build_cpu
from selfplay.parallel_rollout import ParallelCollector
from selfplay.train_v5_campaign import MIX, update
from selfplay.train_v5_extended import make, optimizer
from selfplay.v5_rollouts import roster

OUT = Path("runs/v5_overlap_check")
EXPANDED = Path("data/selfplay/md_evaluation_20261211/expanded_manifest.json")
MODEL_SEED = 12600000
BATCH = 200
SNAPSHOT_EVERY = 10
ARMS = ("sync", "overlap")
SCRATCH_LR = 3e-4


def scratch_state(seed: int) -> dict:
    """Return V5 C weights with every resettable layer drawn afresh from `seed`."""
    model = make("C", "cpu", MODEL_SEED)
    torch.manual_seed(seed)
    for module in model.modules():
        for name in ("reset_parameters", "_reset_parameters"):  # attention uses the second
            if callable(reset := getattr(module, name, None)):
                reset()
    return model.state_dict()


def opponent_at(i: int, seed: int) -> int | None:
    """Return the batch whose starting weights oppose batch `i`, or None for self-play."""
    kind = MIX[i % len(MIX)]
    if kind == "self":
        return None
    # The newest snapshot is at least one batch old, so both arms can always have it ready.
    saved = list(range(0, max(i - 1, 0) + 1, SNAPSHOT_EVERY))
    if kind == "champion":
        return 0
    return saved[-1] if kind == "recent" else random.Random(seed + i).choice(saved[:-1] or saved)


def train(arm, seed, games, workers, nice=0, scratch=False, device="mps") -> list[dict]:
    pool = json.loads(META.read_text())["train"]
    model = make("C", device, MODEL_SEED)
    if scratch:
        model.load_state_dict(scratch_state(seed))
    opt = optimizer(model, fused=True)
    if scratch:
        for group in opt.param_groups:
            group["lr"] = SCRATCH_LR
    snapshots = {}
    history = []

    def save(name):
        OUT.mkdir(parents=True, exist_ok=True)
        torch.save(model.state_dict(), OUT / f"{'scratch_' * scratch}{name}_{seed}.pt")

    batches = games // BATCH
    with ParallelCollector(build_cpu, pool, workers, nice=nice) as collector:

        def start(i):
            version = opponent_at(i, seed)
            if version is not None:
                collector.set_opponent(snapshots[version])
            return collector.submit(model, BATCH, seed + i, league=version is not None)

        def remember(i):
            if i % SNAPSHOT_EVERY == 0:
                snapshots[i] = make("C", "cpu", MODEL_SEED)
                snapshots[i].load_state_dict(model.state_dict())

        remember(0)
        handle = start(0)
        began = time.monotonic()
        for i in range(batches):
            rows, preview = collector.result(handle)
            if arm == "overlap" and i + 1 < batches:
                handle = start(i + 1)
            fresh = arm == "sync" or i == 0
            stats = update(model, opt, "v53", rows, preview, seed + i, device, fresh=fresh)
            remember(i + 1)
            if arm == "sync" and i + 1 < batches:
                handle = start(i + 1)
            stats["seconds"] = time.monotonic() - began
            stats["score"] = float((preview["target"].mean() + 1) / 2)
            history.append(stats)
            if i + 1 == batches * 2 // 3:
                save(f"{arm}_early")
            if (i + 1) % 25 == 0:
                print(arm, seed, (i + 1) * BATCH, round(stats["seconds"], 1), flush=True)
    save(arm)
    (OUT / f"{'scratch_' * scratch}{arm}_{seed}.json").write_text(json.dumps(history))
    return history


def load(arm: str, seed: int, scratch: bool):
    model = build_cpu()
    if arm != "start":
        path = OUT / f"{'scratch_' * scratch}{arm}_{seed}.pt"
        model.load_state_dict(torch.load(path, weights_only=True))
    elif scratch:
        model.load_state_dict(scratch_state(seed))
    return model.requires_grad_(False)


def compare(arm: str, against: str, seed: int, pairs: int, scratch: bool) -> dict:
    """Score `arm` against `against`; "start" shows whether the check trained long enough to see."""
    players = [load(arm, seed, scratch), load(against, seed, scratch)]
    teams = [
        ((EXPANDED.parent / r["file"]).read_text().strip(), 1)
        for r in json.loads(EXPANDED.read_text())
    ]
    trained = {roster(t) for t, _ in json.loads(META.read_text())["train"]}
    if trained & {roster(t) for t, _ in teams}:
        raise ValueError("Development rosters overlap the training pool")
    with patch("offline.arena_v51.pools", return_value={"test": teams}):
        result = arena(players, pairs=pairs, seed=seed + 5000000, batch=64)
    summary = {k: result[k] for k in ("score", "approx_ci95")}
    (OUT / f"compare_{'scratch_' * scratch}{arm}_{against}_{seed}.json").write_text(
        json.dumps(summary)
    )
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("train", "compare"))
    p.add_argument("--arm", choices=ARMS, default="sync")
    p.add_argument("--against", choices=(*ARMS, "sync_early", "start"), default="sync")
    p.add_argument("--seed", type=int, default=88000000)
    p.add_argument("--games", type=int, default=40000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--nice", type=int, default=0)
    p.add_argument("--pairs", type=int, default=1024)
    p.add_argument("--scratch", action="store_true")
    p.add_argument("--device", choices=("mps", "cpu"), default="mps")
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.operation == "train":
        a = args
        train(a.arm, a.seed, a.games, a.workers, a.nice, a.scratch, a.device)
    else:
        result = compare(args.arm, args.against, args.seed, args.pairs, args.scratch)
        print(args.arm, "vs", args.against, args.seed, result)


if __name__ == "__main__":
    main()
