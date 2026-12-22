"""Does playing each batch with weights one update old hurt learning?

Trains matched arms from the champion: `sync` waits for the current weights before playing,
`overlap` plays the next batch while the GPU updates. Both use the same seeds, opponents and
eight updates per 200 games. A direct match on the development rosters then compares them.
The final evaluation pool is never opened.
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


def train(arm: str, seed: int, games: int, workers: int, nice: int = 0) -> dict:
    device = "mps"
    pool = json.loads(META.read_text())["train"]
    model = make("C", device, MODEL_SEED)
    opt = optimizer(model, fused=True)
    snapshots = {}
    history = []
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
            if (i + 1) % 25 == 0:
                print(arm, seed, (i + 1) * BATCH, round(stats["seconds"], 1), flush=True)
    OUT.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), OUT / f"{arm}_{seed}.pt")
    (OUT / f"{arm}_{seed}.json").write_text(json.dumps(history))
    return history


def load(arm: str, seed: int):
    if arm == "start":
        return make("C", "cpu", MODEL_SEED).requires_grad_(False)
    model = build_cpu()
    model.load_state_dict(torch.load(OUT / f"{arm}_{seed}.pt", weights_only=True))
    return model.requires_grad_(False)


def compare(arm: str, against: str, seed: int, pairs: int) -> dict:
    """Score `arm` against `against`; "start" shows whether the check trained long enough to see."""
    players = [load(arm, seed), load(against, seed)]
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
    (OUT / f"compare_{arm}_{against}_{seed}.json").write_text(json.dumps(summary))
    return summary


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("train", "compare"))
    p.add_argument("--arm", choices=ARMS, default="sync")
    p.add_argument("--against", choices=(*ARMS, "start"), default="sync")
    p.add_argument("--seed", type=int, default=88000000)
    p.add_argument("--games", type=int, default=40000)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--nice", type=int, default=0)
    p.add_argument("--pairs", type=int, default=1024)
    args = p.parse_args()
    torch.set_num_threads(1)
    if args.operation == "train":
        train(args.arm, args.seed, args.games, args.workers, args.nice)
    else:
        result = compare(args.arm, args.against, args.seed, args.pairs)
        print(args.arm, "vs", args.against, args.seed, result)


if __name__ == "__main__":
    main()
