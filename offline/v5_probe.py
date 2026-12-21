"""Matched budget changes through the public V5 search and paired simulator."""

import argparse
from dataclasses import asdict, dataclass
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import torch

from offline import v5_midgame as mid
from offline.v5_midgame_search import run_search
from selfplay.v5_teacher import digest, json_digest, save_json

OUT = Path("runs/v5_probe")
SEEDS = (41260000, 42260000, 43260000, 44260000)
ARMS = dict(
    incumbent=(2, 4, 2),
    depth3=(3, 4, 2),
    depth4=(4, 4, 2),
    futures=(2, 4, 4),
    worlds=(2, 8, 2),
    both=(2, 8, 4),
)
SOURCES = [
    Path(__file__),
    Path(mid.__file__),
    Path("offline/v5_midgame_search.py"),
    Path("offline/v5_midgame_continue.py"),
    Path("selfplay/v5_teacher_data.py"),
    Path("src/vgc/rl/rust_search.py"),
    Path("src/vgc/rl/v5_live.py"),
]


@dataclass(frozen=True)
class ProbeBudget:
    worlds: int
    actions: int
    seeds: int
    iterations: int
    rollout_turns: int

    def __post_init__(self):
        if (
            (self.rollout_turns + 1, self.worlds, self.seeds) not in ARMS.values()
            or self.actions != 8
            or self.iterations != 2000
        ):
            raise ValueError("Unplanned search budget")


def budget(mode):
    depth, worlds, draws = ARMS[mode]
    return ProbeBudget(
        worlds=worlds, actions=8, seeds=draws, iterations=2000, rollout_turns=depth - 1
    )


def compare(a, b, mode):
    for key in ("actions", "mapped_actions"):
        if ARMS[mode][1] == 4 and a[key] != b[key]:
            raise ValueError(f"Own actions changed under {mode}")
    if ARMS[mode][1] == 4:
        for x, y in zip(a["worlds"], b["worlds"], strict=True):
            for k in ("obs_sha256", "columns", "priors", "weight"):
                if x[k] != y[k]:
                    raise ValueError(f"World changed under {mode}: {k}")


def probe(game, side, model, seed, fallback, baseline=None, mode="incumbent", predictions=None):
    start = perf_counter()
    with patch.object(game, "budget", budget(mode)):
        record = run_search(game, side, model, seed, fallback)
    record.update(mode=mode, seconds=perf_counter() - start, budget=asdict(budget(mode)))
    if baseline is not None:
        compare(baseline, record, mode)
    # The shared collector enumerates incumbent wires. Include additional legal
    # selections for wider world budgets, then restore the exact original list.
    if mode == "incumbent":
        record["original_mapping"] = record["mapped_actions"].copy()
    elif ARMS[mode][1] != 4:
        if record["choice"] not in baseline["mapped_actions"]:
            baseline["mapped_actions"].append(record["choice"])
    return record


def collect(seed, folder, count=48):
    torch.set_num_threads(1)
    mid.readiness()
    if digest(mid.CHECKPOINT) != mid.LADDER_SHA256:
        raise ValueError("Checkpoint changed")
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    _, pool = mid.load_pools()
    team = mid.TEAM.read_text().strip()
    fit = mid.fit_forecasts(mid.LADDER_SHA256)
    schedule = mid.root_schedule(pool, count, mid.TARGETS, seed)
    plan = dict(
        seed=seed,
        terminal_seed=seed + 1,
        checkpoint_sha256=mid.LADDER_SHA256,
        team_sha256=digest(mid.TEAM),
        pool_sha256=json_digest(pool),
        schedule=schedule,
        sources={str(p): digest(p) for p in SOURCES},
        repeats=12,
        budgets={k: asdict(budget(k)) for k in ARMS},
    )
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "plan.json", plan)
    with patch.object(mid, "MODES", tuple(ARMS)), patch.object(mid, "run_search", probe):
        cases, rows = mid.choose_roots(model, pool, team, schedule, fit, budget("incumbent"), seed)
    for row in rows:
        original = row["searches"]["incumbent"]
        original["mapped_actions"] = original.pop("original_mapping")
    save_json(folder / "roots.json", dict(plan=plan, rows=rows))
    points, replies, seeds, draws, branches = mid.continue_cases(model, cases, 12, seed + 1, 32)
    for i, r in enumerate(rows):
        r.update(
            terminal=points[i].tolist(),
            opponent_replies=replies[i],
            terminal_simulator_seeds=seeds[i].tolist(),
            terminal_action_seeds=draws[i].tolist(),
        )
    save_json(
        folder / "results.json", dict(plan=plan, rows=rows, distinct_terminal_branches=branches)
    )
    print("Complete", seed, branches)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("seed", type=int)
    parser.add_argument("--smoke", action="store_true")
    args = parser.parse_args()
    collect(args.seed, OUT / str(args.seed), 1 if args.smoke else 48)
