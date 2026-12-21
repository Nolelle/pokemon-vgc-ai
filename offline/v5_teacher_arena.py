"""Paired public-search on/off evaluation for the matched V5 teacher pilot."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import replace
from hashlib import sha256
import time

import numpy as np
import torch

from offline.arena_v51 import _summary
from selfplay.v5_rollouts import roster
from selfplay.v5_teacher_data import PublicGame, choose_preview, map_search_result, raw_choice
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import select_search_action_index


CELLS = (
    "parent_raw",
    "parent_search",
    "control_raw",
    "control_search",
    "student_raw",
    "student_search",
)
CONTRASTS = (
    ("parent_search", "parent_raw"),
    ("control_raw", "parent_raw"),
    ("student_raw", "parent_raw"),
    ("student_search", "parent_search"),
    ("student_raw", "control_raw"),
    ("student_search", "control_search"),
    ("control_search", "control_raw"),
    ("student_search", "student_raw"),
)


def schedule(pool, pairs, seed):
    rng = np.random.default_rng(seed)
    weights = np.asarray([w for _, w in pool], dtype=float)
    rosters = [roster(t) for t, _ in pool]
    result = []
    for pair in range(pairs):
        a, b = rng.choice(len(pool), 2, replace=False, p=weights / weights.sum()).tolist()
        while rosters[a] == rosters[b]:
            b = int(rng.integers(len(pool)))
        result.append(
            dict(
                pair=pair,
                teams=[a, b],
                simulator_seed=rng.integers(1, 65536, 4).tolist(),
                action_seeds=rng.integers(0, 2**31, 2).tolist(),
                search_seeds=rng.integers(0, 2**31, 2).tolist(),
            )
        )
    return result


@torch.no_grad()
def play(worker, tag, parent, player, pool, spec, candidate_seat, use_search, budget):
    teams = [pool[i][0] for i in spec["teams"]]
    game = PublicGame(worker, tag, teams, spec["simulator_seed"], budget)
    rng = [np.random.default_rng(s) for s in spec["action_seeds"]]
    search_rng = [np.random.default_rng(s) for s in spec["search_seeds"]]
    preview = {i: choose_preview(game, i, parent, rng[i]) for i in range(2)}
    counters = dict(
        requests=0,
        move_search_requests=0,
        search_success=0,
        search_fallbacks=0,
        search_overrides=0,
        search_seconds=0.0,
    )
    try:
        game.step(preview)
        for _ in range(1000):
            if game.battle.over:
                break
            choices = {}
            for side in range(2):
                kind = game.battle.request_kind(side)
                if kind == "wait":
                    continue
                legal = {str(choice) for choice in game.battle.legal_choices(side)}
                if not legal:
                    raise ValueError("No true legal action")
                policy = player if side == candidate_seat else parent
                if side == candidate_seat:
                    counters["requests"] += 1
                # Compare search against the highest-probability legal pair.
                raw = raw_choice(game, side, policy)
                wire = raw
                if use_search and side == candidate_seat and kind == "move" and len(legal) > 1:
                    counters["move_search_requests"] += 1
                    start = time.monotonic()
                    result, audit = game.search(side, policy, search_rng[side])
                    counters["search_seconds"] += time.monotonic() - start
                    mapped = map_search_result(game, side, result, audit)
                    if mapped is None:
                        counters["search_fallbacks"] += 1
                    else:
                        # Apply exactly the live policy's root mixture-selection rule.
                        mapped_result = replace(
                            result, actions=tuple(mapped), probabilities=tuple(mapped.values())
                        )
                        wire = mapped_result.actions[
                            select_search_action_index(mapped_result, search_rng[side])
                        ]
                        counters["search_success"] += 1
                        counters["search_overrides"] += int(wire != raw)
                if wire not in legal:
                    raise ValueError("Evaluated policy submitted an illegal choice")
                choices[side] = wire
            if not choices:
                raise ValueError("Evaluation has no actionable requests")
            game.step(choices)
        if not game.battle.over:
            raise ValueError("Unfinished evaluation battle")
        return dict(
            winner=game.battle.winner,
            turn=int(game.battle.turn),
            preview=list(preview.values()),
            public_log_sha256=sha256("\n".join(game.battle.log("spectator")).encode()).hexdigest(),
            **counters,
        )
    finally:
        game.close()


def difference(rows_a, rows_b, rosters):
    """Paired score difference, with repeated roster matchups sharing a cluster."""
    if len(rows_a) != len(rows_b) or not rows_a:
        raise ValueError("Paired comparison size mismatch")
    clusters = defaultdict(list)
    changes = []
    for a, b in zip(rows_a, rows_b, strict=True):
        for k in ("pair", "teams", "simulator_seed", "action_seeds", "search_seeds", "preview"):
            if a[k] != b[k]:
                raise ValueError(f"Unmatched evaluation {k}")
        delta = a["score"] - b["score"]
        changes.append(delta)
        clusters[tuple(sorted(rosters[i] for i in a["teams"]))].append(delta)
    mean = float(np.mean(changes))
    interval = None
    if len(clusters) > 1:
        n = len(changes)
        k = len(clusters)
        squared = sum(sum(x - mean for x in group) ** 2 for group in clusters.values())
        half_width = 1.96 * np.sqrt(squared * k / (k - 1)) / n
        interval = [max(-1.0, mean - float(half_width)), min(1.0, mean + float(half_width))]
    return dict(
        difference=mean, approx_ci95=interval, pairs=len(changes), matchup_blocks=len(clusters)
    )


def summarize(rows_by_cell, rosters):
    if set(rows_by_cell) != set(CELLS):
        raise ValueError("Incomplete evaluation cells")
    cells = {}
    for name, rows in rows_by_cell.items():
        for expected_pair, row in enumerate(rows):
            if row["pair"] != expected_pair or len(row["legs"]) != 2:
                raise ValueError("Incomplete evaluation pair")
            if row["winners"] != [leg["winner"] for leg in row["legs"]]:
                raise ValueError("Inconsistent winners")
            for leg in row["legs"]:
                if leg["preview"] != row["preview"]:
                    raise ValueError("Preview changed between seats")
                if leg["search_success"] + leg["search_fallbacks"] != leg["move_search_requests"]:
                    raise ValueError("Incomplete search accounting")
                if name.endswith("_raw") and leg["move_search_requests"]:
                    raise ValueError("Raw evaluation called search")
        summary = _summary(rows, rosters)
        for k in (
            "requests",
            "move_search_requests",
            "search_success",
            "search_fallbacks",
            "search_overrides",
            "search_seconds",
        ):
            summary[k] = sum(leg[k] for row in rows for leg in row["legs"])
        cells[name] = summary
        if name == "parent_raw" and any(row["score"] != 0.5 for row in rows):
            raise ValueError("Parent-versus-parent seat-swap sanity check failed")
    return dict(
        cells=cells,
        comparisons={
            f"{a}_minus_{b}": difference(rows_by_cell[a], rows_by_cell[b], rosters)
            for a, b in CONTRASTS
        },
    )


@torch.no_grad()
def evaluate(parent, models, pool, *, pairs, seed, budget):
    """Same frozen opponent, fixed parent preview, simulator seed and seat order in all cells."""
    roster_ids = [roster(t) for t, _ in pool]
    matchups = schedule(pool, pairs, seed)
    rows_by_cell = {}
    models = {**models, "parent": parent}
    with ReplicaRustWorker() as worker:
        for cell in CELLS:
            model_name, mode = cell.split("_")
            rows = []
            start = time.monotonic()
            for spec in matchups:
                legs = [
                    play(
                        worker,
                        f"eval-{cell}-{spec['pair']}-{seat}",
                        parent,
                        models[model_name],
                        pool,
                        spec,
                        seat,
                        mode == "search",
                        budget,
                    )
                    for seat in (0, 1)
                ]
                rows.append(
                    dict(
                        **spec,
                        preview=legs[0]["preview"],
                        winners=[leg["winner"] for leg in legs],
                        legs=legs,
                    )
                )
                print(cell, spec["pair"] + 1, "/", pairs, flush=True)
            rows_by_cell[cell] = rows
            print(cell, "elapsed_seconds", round(time.monotonic() - start, 2), flush=True)
    return dict(
        **summarize(rows_by_cell, roster_ids),
        rows=rows_by_cell,
        rosters=[list(r) for r in roster_ids],
        seed=seed,
    )
