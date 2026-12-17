"""Time disposable V5 league rollouts and updates on a Mac. Reads training state only."""

import argparse
import copy
import json
import multiprocessing
import platform
from pathlib import Path
import re
import resource
import subprocess
import time
import traceback

import torch

from offline.evaluate_md_waves import digest
from selfplay.train_v5_campaign import make, snapshot
from selfplay.train_v53 import update
from selfplay.v5_league_rollout import collect

ROLES = ("self", "frozen")


def memory():
    pressure = subprocess.check_output(["memory_pressure", "-Q"], text=True)
    vm = subprocess.check_output(["vm_stat"], text=True)
    return {
        "free_percent": int(re.search(r"free percentage: (\d+)%", pressure)[1]),
        "swapouts": int(re.search(r"(?m)^Swapouts:\s+(\d+)", vm)[1]),
    }


def benchmark_worker(root, games, workers, index, trials, barrier, queue):
    try:
        torch.set_num_threads(1)
        if not torch.backends.mps.is_available():
            raise RuntimeError("Metal Performance Shaders (MPS) is unavailable")
        # Apple unified memory is shared by the workers and the rest of the Mac.
        torch.mps.set_per_process_memory_fraction(0.35 if workers == 2 else 0.65)
        device = "mps"
        train = json.loads((root / "meta.json").read_text())["train"]
        state = torch.load(root / "v5/latest.pt", weights_only=True, map_location="cpu")
        if state["arm"] != "v5" or state["config"]["meta"] != digest(root / "meta.json"):
            raise ValueError("Checkpoint and training team pool disagree")
        frozen_games = state["games"] - 10000
        frozen = snapshot(root, "v5", frozen_games, state["config"], device)
        model = make("v5", device)
        optimizer = torch.optim.AdamW(
            [
                {"params": model.base.parameters()},
                {"params": [p for n, p in model.named_parameters() if not n.startswith("base.")]},
            ]
        )

        for repeat, role, seed in trials:
            model.load_state_dict(state["model"])
            optimizer.load_state_dict(copy.deepcopy(state["optimizer"]))
            seed += index * 1000
            torch.mps.synchronize()
            barrier.wait(timeout=90)
            start = time.monotonic()
            decisions, previews = collect(
                model, train, games, seed, device, opponent=frozen if role == "frozen" else None
            )
            torch.mps.synchronize()
            end_rollout = time.monotonic()
            expected_previews = games * (2 if role == "self" else 1)
            if len(previews["obs"]) != expected_previews:
                raise ValueError("Unexpected learner preview count")
            rollout_memory = torch.mps.driver_allocated_memory()
            stats = update(model, optimizer, "v53", decisions, previews, seed, device)
            torch.mps.synchronize()
            end = time.monotonic()
            if stats["steps"] != 8:
                raise ValueError("Unexpected optimizer step count")
            queue.put(
                dict(
                    index=index,
                    repeat=repeat,
                    role=role,
                    seed=seed,
                    games=games,
                    start=start,
                    end_rollout=end_rollout,
                    end=end,
                    v5_games=state["games"],
                    frozen_games=frozen_games,
                    preview_rows=len(previews["obs"]),
                    decision_rows=stats["decisions"],
                    optimizer_steps=stats["steps"],
                    driver_rollout_bytes=rollout_memory,
                    driver_update_bytes=torch.mps.driver_allocated_memory(),
                    process_peak_rss_bytes=resource.getrusage(resource.RUSAGE_SELF).ru_maxrss,
                )
            )
            del decisions, previews
    except BaseException:
        barrier.abort()
        queue.put({"error": traceback.format_exc()})


def measure(ctx, root, games, workers, repeats):
    before = memory()
    if before["free_percent"] < 35:
        raise RuntimeError(f"Too little memory headroom before starting: {before}")
    # Warm both paths, then alternate their order to reduce timing drift.
    trials = [(0, role, 12560000) for role in ROLES]
    for repeat in range(1, repeats + 1):
        roles = ROLES if repeat % 2 else ROLES[::-1]
        trials.extend((repeat, role, 12560010 + repeat) for role in roles)
    barrier, queue = ctx.Barrier(workers), ctx.Queue()
    processes = [
        ctx.Process(target=benchmark_worker, args=(root, games, workers, i, trials, barrier, queue))
        for i in range(workers)
    ]
    for p in processes:
        p.start()
    try:
        rows = []
        for _ in range(len(trials) * workers):
            row = queue.get(timeout=120)
            if "error" in row:
                raise RuntimeError(row["error"])
            rows.append(row)
            print(
                f"{workers}x{games} worker {row['index']} {row['role']} repeat "
                f"{row['repeat']}: {row['end'] - row['start']:.2f}s "
                f"driver={row['driver_update_bytes'] / 2**30:.2f}GiB",
                flush=True,
            )
        for p in processes:
            p.join(timeout=15)
            if p.exitcode != 0:
                raise RuntimeError(f"Worker exited with code {p.exitcode}")
    finally:
        for p in processes:
            if p.is_alive():
                p.terminate()
                p.join(timeout=5)
        queue.close()
    after = memory()
    return dict(games=games, workers=workers, before=before, after=after, samples=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/v5_campaign_long"))
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--sizes", type=int, nargs="+", default=(200, 256, 384, 512))
    parser.add_argument("--workers", type=int, nargs="+", choices=(1, 2), default=(1, 2))
    parser.add_argument("--repeats", type=int, default=3)
    args = parser.parse_args()
    if min(args.sizes) < 1 or args.repeats < 1:
        parser.error("Positive sizes and repetition count required")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    ctx = multiprocessing.get_context("spawn")
    out = dict(
        machine=platform.platform(),
        chip=subprocess.check_output(
            ["sysctl", "-n", "machdep.cpu.brand_string"], text=True
        ).strip(),
        ram_bytes=int(subprocess.check_output(["sysctl", "-n", "hw.memsize"])),
        torch=torch.__version__,
        root=str(args.root),
        checkpoint_sha256=digest(args.root / "v5/latest.pt"),
        configurations=[],
    )
    with args.out.open("x") as f:
        json.dump(out, f, indent=2)
    for workers in args.workers:
        for games in args.sizes:
            print(f"Starting {workers}x{games}", flush=True)
            result = measure(ctx, args.root, games, workers, args.repeats)
            out["configurations"].append(result)
            tmp = args.out.with_suffix(".tmp")
            tmp.write_text(json.dumps(out, indent=2, allow_nan=False) + "\n")
            tmp.replace(args.out)
            before, after = result["before"], result["after"]
            if after["free_percent"] < 30 or after["swapouts"] - before["swapouts"] > 4096:
                raise RuntimeError(
                    f"Stopped between cases after memory pressure: {before} -> {after}"
                )


if __name__ == "__main__":
    main()
