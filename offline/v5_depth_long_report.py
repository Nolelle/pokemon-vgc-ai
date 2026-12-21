"""Evaluate frozen 250k/500k checkpoints, independently verify seat results, and pool by roster."""

import argparse
import fcntl
import json
from pathlib import Path
import time
from unittest.mock import patch

import torch

from offline.arena_v51 import _summary
from offline.v5_followup_report import summarize
from selfplay.v5_depth_long import OUT, PARENTS, STOPS, FAST, base, folder, inputs, restore

STANDARD = (("8", "6"), ("8", "parent"), ("6", "parent"))
RATE = ((FAST, "8"), (FAST, "6"), (FAST, "parent"))


def wait_for(paths, wait):
    while not all(p.exists() for p in paths):
        if not wait:
            raise ValueError(f"Missing milestone {paths}")
        with (OUT / "lock").open() as lock:
            try:
                fcntl.flock(lock, fcntl.LOCK_SH | fcntl.LOCK_NB)
            except BlockingIOError:
                time.sleep(45)
                continue
            if not all(p.exists() for p in paths):
                raise RuntimeError("Trainer stopped before checkpoint")


def check_result(r, rosters, seed, count):
    rows = r["results"]
    if (
        r["seed"] != seed
        or len(rows) != count
        or any(row["pair"] != i or len(row["winners"]) != 2 for i, row in enumerate(rows))
    ):
        raise ValueError("Unexpected evaluation schedule")
    if any(r[k] != v for k, v in _summary(rows, rosters).items()):
        raise ValueError("Invalid seat summary")
    return [(tuple(sorted(rosters[i] for i in row["teams"])), row["score"]) for row in rows]


def evaluate(seed, stop, rate, wait, verify):
    arms = [FAST, "8", "6"] if rate else ["8", "6"]
    paths = {arm: folder(seed, arm) / f"{stop}.pt" for arm in arms}
    wait_for(list(paths.values()), wait)
    players = {}
    hashes = {}
    starts = {}
    for arm, path in paths.items():
        src, identity, data = inputs(seed, arm)
        model, _, h = restore(identity, "cpu", path)
        if h[-1]["games"] != stop:
            raise ValueError("Wrong training budget")
        players[arm] = model.eval()
        hashes[arm] = base.digest(path)
        starts[arm] = h[500 if seed == PARENTS[seed] else 0]["draw_hash"]
    if rate and starts[FAST] != starts["8"] or seed != PARENTS[seed] and starts["8"] != starts["6"]:
        raise ValueError("Unmatched starting trajectories")
    players["parent"] = base.snapshot(src, "C", base.TOTAL, identity["plan"]["parent"], "cpu")
    hashes["parent"] = identity["plan"]["snapshots"][str(base.TOTAL)]
    pool = data["expanded"]
    rosters = [base.roster(t) for t, _ in pool]
    count = 1250 if stop == 250000 else 5000
    rng = seed + 6400000 + stop
    target = OUT / "evaluation" / str(stop) / str(seed)
    target.mkdir(parents=True, exist_ok=True)
    ref = None
    groups = {}
    for a, b in RATE if rate else STANDARD:
        key = f"{a}_vs_{b}"
        path = target / f"{key}.json"
        plan = dict(
            match=[a, b],
            models=[hashes[a], hashes[b]],
            stop=stop,
            seed=seed,
            rng=rng,
            pairs=count,
            pool="expanded",
            teams=rosters,
            arena=base.digest(Path("offline/arena_v51.py")),
        )
        plan = json.loads(json.dumps(plan))
        if not path.exists():
            if verify:
                raise ValueError(f"Missing result {path}")
            with patch("offline.arena_v51.pools", return_value={"test": pool}):
                r = base.arena([players[a], players[b]], pairs=count, seed=rng, batch=64)
            r.pop("manifest")
            base.save_json(path, dict(plan=plan, result=r))
        entry = json.loads(path.read_text())
        if entry["plan"] != plan:
            raise ValueError(f"Input drift {path}")
        r = entry["result"]
        groups[key] = check_result(r, rosters, rng, count)
        schedule = [(row["teams"], row["simulator_seed"], row["preview"]) for row in r["results"]]
        if ref is not None and ref != schedule:
            raise ValueError("Different draws")
        ref = schedule
        print(stop, seed, key, r["score"], flush=True)
    return groups


def report(stop, wait, verify):
    panels = {}
    order = (
        [(s, False) for s in base.SEEDS]
        + [(s, True) for s in base.SEEDS]
        + [(s, False) for s in PARENTS if s != PARENTS[s]]
    )
    for seed, rate in order:
        groups = evaluate(seed, stop, rate, wait, verify)
        title = "Rate" if rate else "Primary" if seed == PARENTS[seed] else "Repeat"
        for key, g in groups.items():
            panels.setdefault((title, key), []).append(g)
    lines = [
        f"# Matched depth results at {stop:,} games",
        "",
        "Each repeat starts from the same parent as its primary run with fresh training draws. Rate changes only the two added blocks after game 100,000. Intervals group repeated opponent roster pairs across both seeds.",
        "",
        "| Study | Match | Games | Seed 1 | Seed 2 | Score | Approximate 95% interval |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    for (title, key), groups in panels.items():
        a, b, score, low, high = summarize(groups)
        lines.append(
            f"| {title} | {key} | {sum(map(len, groups)) * 2:,} | {a:.2%} | {b:.2%} | {score:.2%} | {low:.2%} to {high:.2%} |"
        )
    text = "\n".join(lines) + "\n"
    (OUT / f"report_{stop}.md").write_text(text)
    print(text, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--wait", action="store_true")
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    base.readiness()
    with (OUT / "evaluation.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        for stop in STOPS:
            report(stop, args.wait, args.verify)
