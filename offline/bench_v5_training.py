"""Time the V5 training path (collect + update) and fingerprint what it produces.

Loads a finished V5 C checkpoint read-only, trains a throwaway in-memory copy and never
writes a checkpoint. The fingerprint covers every tensor a batch yields, so a faster
collector can be proved identical on CPU, where the network is deterministic.
"""

from __future__ import annotations

import argparse
import cProfile
import hashlib
import json
import pstats
import resource
import time
from pathlib import Path

import torch

from selfplay.train_v5_campaign import update
from selfplay.train_v5_extended import make, optimizer
from selfplay.fast_policy import speed_up
from selfplay.flat_optimizer import Flat
from selfplay.parallel_rollout import ParallelCollector
from selfplay.shared_update import update as shared_update
from selfplay.v5_league_rollout import collect

CHECKPOINT = Path("runs/v5_extended/12600000/C/policy_1500000.pt")
META = Path("runs/v5_campaign_long/meta.json")


def load(device):
    model = make("C", device, 12600000)
    state = torch.load(CHECKPOINT, map_location="cpu", weights_only=True)
    model.load_state_dict(state["model"])
    return model


def build_cpu():
    return make("C", "cpu", 12600000)


def fingerprint(*groups):
    h = hashlib.sha256()
    for group in groups:
        for key in sorted(group):
            value = group[key].contiguous()
            h.update(f"{key}{tuple(value.shape)}{value.dtype}".encode())
            h.update(value.numpy().tobytes())
    return h.hexdigest()


def is_league(mode, i):
    """40% self-play and 60% against a snapshot, like the campaign's MIX."""
    return mode == "league" or (mode == "mixed" and i % 5 >= 2)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--device", default="mps", choices=("mps", "cpu"))
    p.add_argument("--games", type=int, default=200)
    p.add_argument("--batches", type=int, default=4)
    p.add_argument("--warmup", type=int, default=1)
    p.add_argument("--seed", type=int, default=99000000)
    p.add_argument("--mode", choices=("self", "league", "mixed"), default="mixed")
    p.add_argument("--no-update", action="store_true")
    p.add_argument("--profile", action="store_true")
    p.add_argument("--torch-threads", type=int, default=1)
    p.add_argument("--workers", type=int, default=0, help="CPU collectors; 0 uses the device")
    p.add_argument("--overlap", action="store_true", help="Play the next batch during updates")
    p.add_argument("--gpu-share", type=float, help="Split updates; the workers learn the rest")
    p.add_argument("--no-fused", action="store_true")
    p.add_argument("--nice", type=int, default=0)
    args = p.parse_args()
    if args.gpu_share is not None and (args.overlap or not args.workers):
        p.error("--gpu-share needs --workers and cannot be combined with --overlap")
    torch.set_num_threads(args.torch_threads)
    pool = json.loads(META.read_text())["train"]
    model = load(args.device)
    frozen = load(args.device).requires_grad_(False)
    opt = optimizer(model, fused=not args.no_fused)
    if args.gpu_share is not None:
        opt = Flat(speed_up(model), opt)
    workers = None
    if args.workers:
        workers = ParallelCollector(build_cpu, pool, args.workers, nice=args.nice)
        workers.set_opponent(frozen)
    handle = None
    prof = cProfile.Profile()
    rows = []
    for i in range(args.warmup + args.batches):
        league = is_league(args.mode, i)
        if args.profile and i >= args.warmup:
            prof.enable()
        t0 = time.perf_counter()
        c0 = time.process_time()
        if args.overlap:
            handle = handle or workers.submit(model, args.games, args.seed + i, league=league)
            r, pv = workers.result(handle)
            handle = workers.submit(
                model, args.games, args.seed + i + 1, league=is_league(args.mode, i + 1)
            )
        elif workers:
            r, pv = workers.collect(model, args.games, args.seed + i, league=league)
        else:
            r, pv = collect(
                model,
                pool,
                args.games,
                args.seed + i,
                args.device,
                opponent=frozen if league else None,
            )
        t1 = time.perf_counter()
        if args.gpu_share is not None:
            shared_update(
                model, opt, workers, r, pv, args.seed + i, args.device, gpu_share=args.gpu_share
            )
        elif not args.no_update:
            update(
                model,
                opt,
                "v53",
                r,
                pv,
                args.seed + i,
                args.device,
                fresh=not args.overlap or i == 0,
            )
        t2 = time.perf_counter()
        prof.disable()
        row = dict(
            league=league,
            decisions=len(r["obs"]),
            collect=round(t1 - t0, 3),
            update=round(t2 - t1, 3),
            cpu=round(time.process_time() - c0, 3),
            digest=fingerprint(r, pv)[:16],
        )
        print(json.dumps(row), flush=True)
        if i >= args.warmup:
            rows.append(row)
    total = sum(r["collect"] + r["update"] for r in rows)
    print(
        json.dumps(
            dict(
                games_per_second=round(args.games * len(rows) / total, 1),
                decisions_per_second=round(sum(r["decisions"] for r in rows) / total),
                collect_share=round(sum(r["collect"] for r in rows) / total, 3),
                peak_rss_mb=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss >> 20,
                mps_mb=torch.mps.driver_allocated_memory() >> 20 if args.device == "mps" else 0,
            )
        )
    )
    if workers:
        workers.close()
    if args.profile:
        pstats.Stats(prof).sort_stats("tottime").print_stats(38)


if __name__ == "__main__":
    main()
