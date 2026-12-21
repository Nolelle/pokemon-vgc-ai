"""Matched full games changing only the solver's opponent prior exponent (0.10)."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
from hashlib import sha256
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_coverage_diverse as reference
from offline import v5_coverage_pool as pool
from offline import v5_coverage_pool_games as games
from offline import v5_full_game as base
from selfplay.v5_teacher import digest, json_digest, load_parent, save_json
from vgc.rl import rust_search as search

OUT = Path("runs/v5_diagnose_flat")
REFERENCE = pool.OUT / "diverse8" / "plan.json"
FIT = Path("runs/v5_diagnose_priors/fit.json")
EXPONENT = 0.10
ARMS = ("original", "flat")


def transform(prior, exponent):
    p = np.asarray(prior, dtype=float)
    if not len(p) or not np.isfinite(p).all() or (p <= 0).any():
        raise ValueError("Opponent prior must be finite and positive")
    return p if exponent == 1.0 else p**exponent


def normalized(prior):
    p = np.asarray(prior, dtype=float)
    return (p / p.sum()).tolist()


def instrument_solver(original, exponent, snapshots):
    """The sole intervention is at the solver's prior callback, after matrix evaluation."""

    def solve(public, sampled, select, evaluate, **kwargs):
        if snapshots:
            raise ValueError("Expected one two-turn matrix solver invocation")
        config = {
            k: kwargs[k]
            for k in (
                "max_actions",
                "max_opponent_actions",
                "max_worlds",
                "iterations",
                "worst_case_weight",
            )
        }
        if (
            config["max_actions"] != 8
            or config["max_opponent_actions"] != 8
            or config["iterations"] != 2000
            or config["worst_case_weight"] != 0.5
        ):
            raise ValueError("Unexpected solver configuration")
        original_prior = kwargs["opponent_priors"]
        matrices, priors = [], []

        def capture_matrix(root, rows, columns):
            # Return the actual untouched array. Fingerprints prove the payoffs can be
            # compared between treatments on identical public roots and simulator draws.
            matrix = evaluate(root, rows, columns)
            data = np.asarray(matrix)
            matrices.append(
                dict(
                    rows=list(rows),
                    columns=list(columns),
                    shape=list(data.shape),
                    sha256=sha256(data.tobytes()).hexdigest(),
                )
            )
            return matrix

        def reweight(obs, columns):
            before = original_prior(obs, columns)
            after = transform(before, exponent)
            priors.append(
                dict(columns=list(columns), raw=normalized(before), applied=normalized(after))
            )
            # Keep the original callback return object for the incumbent.
            return before if exponent == 1.0 else after.tolist()

        result = original(
            public, sampled, select, capture_matrix, **{**kwargs, "opponent_priors": reweight}
        )
        worlds = []
        for matrix, prior, world, cols in zip(
            matrices, priors, sampled, result.opponent_actions, strict=True
        ):
            if matrix["columns"] != list(cols) or prior["columns"] != list(cols):
                raise ValueError("Solver column ordering changed")
            worlds.append(dict(weight=float(world.weight), matrix=matrix, **prior))
        snapshots.append(dict(config=config, worlds=worlds))
        return result

    return solve


def check_audit(audit, width, exponent=None):
    if (
        width != 8
        or audit["opponent_width_requested"] != 8
        or audit["opponent_width_effective"] not in (0, 8)
        or audit["opponent_diversity"]
        or "selective_blend" in audit
        or audit.get("own_prior_cutoff", 0.01) != 0.01
    ):
        raise ValueError("Search differs from the original eight-column treatment")
    recorded = audit.get("prior_exponent")
    if recorded not in (1.0, EXPONENT) or (exponent is not None and recorded != exponent):
        raise ValueError("Incorrect prior exponent")
    trace = audit.get("prior_transform")
    if audit.get("cancelled") or audit.get("reviving_fallback"):
        if trace is None:
            return
    if trace is None:
        raise ValueError("Completed search has no prior transform evidence")
    config = trace["config"]
    if config != dict(
        max_actions=8,
        max_opponent_actions=8,
        max_worlds=audit["effective_world_limit"],
        iterations=2000,
        worst_case_weight=0.5,
    ):
        raise ValueError("Solver settings changed")
    if audit["effective_seed_count"] not in (2, 4) or audit["effective_world_limit"] not in (6, 10):
        raise ValueError("Unexpected effective search budget")
    for world, reply in zip(trace["worlds"], audit["opponent_replies"], strict=True):
        if (
            world["columns"] != reply["selected_wires"]
            or reply["baseline_wires"] != world["columns"]
            or reply["baseline"] != reply["selected"]
            or world["weight"] != reply["weight"]
            or world["matrix"]["shape"][1] != len(world["columns"])
            or world["matrix"]["columns"] != world["columns"]
        ):
            raise ValueError("Opponent candidates or worlds changed")
        original = np.asarray(world["raw"])
        applied = np.asarray(world["applied"])
        if len(original) != len(world["columns"]) or not np.isclose(original.sum(), 1):
            raise ValueError("Malformed original prior")
        np.testing.assert_allclose(
            applied, normalized(transform(original, recorded)), atol=1e-14, rtol=1e-13
        )


def configured_search(width):
    if width != 8:
        raise ValueError("The diagnostic requires eight columns")

    def run(*args, selective_blend, **kwargs):
        if any(kwargs[k] != v for k, v in asdict(base.BUDGET).items()):
            raise ValueError("Search settings differ from the fixed full-game panel")
        exponent = EXPONENT if selective_blend else 1.0
        snapshots = []
        with patch.object(
            search,
            "search_sampled_worlds",
            instrument_solver(search.search_sampled_worlds, exponent, snapshots),
        ):
            result, audit = games.search_public_rust(
                *args,
                **kwargs,
                opponent_actions=8,
                opponent_diversity=False,
                selective_blend=False,
                record_replies=True,
            )
        audit["prior_exponent"] = exponent
        audit["prior_transform"] = snapshots[0] if snapshots else None
        check_audit(audit, width, exponent)
        return result, audit

    return run


def plan(rosters):
    prior = json.loads(REFERENCE.read_text())
    if reference.plan(rosters) != prior or prior["pairs"] != 96:
        raise ValueError("Rebuilt pool, schedules or frozen search settings differ")
    fitted = json.loads(FIT.read_text())
    if fitted["model"]["8"]["alpha"] != EXPONENT:
        raise ValueError("Opponent prior exponent differs from the earlier fit")
    return dict(
        **{key: value for key, value in prior.items() if key != "treatments"},
        treatments={
            "original": {"opponent_prior_exponent": 1.0},
            "flat": {"opponent_prior_exponent": EXPONENT},
        },
        fitted_prior_sha256=digest(FIT),
        paired_diverse_plan_sha256=digest(REFERENCE),
        diagnostic_source_sha256=digest(Path(__file__)),
    )


def play_pair(worker, model, spec, roster, ladder):
    with patch.multiple(games, configured_search=configured_search, check_audit=check_audit):
        row = games.play_pair(worker, model, spec, roster, ladder, 8)
    row["legs"] = [reference.convert_leg(leg, "wider", "flat") for leg in row["legs"]]
    return row


def verify_leg(worker, model, teams, spec, leg):
    for group in leg["steps"]:
        for row in group:
            if row["search"] is not None:
                check_audit(row["search"]["audit"], 8, EXPONENT if row["mode"] == "flat" else 1.0)
    harness_leg = reference.convert_leg(leg, "flat", "wider")
    with patch.object(games, "check_audit", check_audit):
        games.verify_leg(
            worker,
            f"coverage-{spec['pair']}-{harness_leg['arm']}",
            model,
            teams,
            spec,
            harness_leg,
            8,
        )


def summarize(rows):
    harness = [
        {**r, "legs": [reference.convert_leg(leg, "flat", "wider") for leg in r["legs"]]}
        for r in rows
    ]

    def relabel(value):
        if isinstance(value, dict):
            return {("flat" if k == "wider" else k): relabel(v) for k, v in value.items()}
        if isinstance(value, list):
            return [relabel(v) for v in value]
        return value

    data = relabel(games.summarize(harness))
    data["outcomes"] = dict(
        improvements=sum(r["scores"][1] > r["scores"][0] for r in rows),
        losses=sum(r["scores"][1] < r["scores"][0] for r in rows),
        unchanged=sum(r["scores"][1] == r["scores"][0] for r in rows),
    )
    counts = Counter()
    for row in rows:
        incumbent = json.loads(
            (REFERENCE.parent / f"pair-{row['spec']['pair']:03d}.json").read_text()
        )
        counts["reference_outcome_equal"] += incumbent["scores"][0] == row["scores"][0]
        counts["reference_trajectory_equal"] += (
            incumbent["legs"][0]["public_log_sha256"] == row["legs"][0]["public_log_sha256"]
        )
        for leg in row["legs"]:
            for group in leg["steps"]:
                for decision in group:
                    if decision["search"] is None:
                        continue
                    trace = decision["search"]["audit"].get("prior_transform")
                    if trace is not None:
                        counts[f"{decision['mode']}_solver_calls"] += 1
                        counts[f"{decision['mode']}_worlds"] += len(trace["worlds"])
    data["verification"] = dict(counts)
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1), default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    torch.set_num_threads(1)
    rosters = pool.verify()
    expected = plan(rosters)
    plan_sha = json_digest(expected)
    OUT.mkdir(parents=True, exist_ok=True)
    plan_file = OUT / "plan.json"
    with (OUT / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if plan_file.exists():
            if json.loads(plan_file.read_text()) != expected:
                raise ValueError("Frozen diagnostic plan changed")
        elif args.verify:
            raise ValueError("Missing diagnostic plan")
        else:
            save_json(plan_file, expected)
    model = load_parent(base.CHECKPOINT)
    ladder = base.TEAM.read_text().strip()
    results = []
    with base.ReplicaRustWorker() as worker:
        for spec in expected["schedule"]:
            i = spec["pair"]
            if not args.verify and i % 2 != args.shard:
                continue
            path = OUT / f"pair-{i:03}.json"
            roster = rosters[spec["opponent"]]
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists() and not args.verify:
                    row = play_pair(worker, model, spec, roster, ladder)
                    save_json(path, dict(**row, plan_sha256=plan_sha))
                row = json.loads(path.read_text())
                if (
                    row["spec"] != spec
                    or row["plan_sha256"] != plan_sha
                    or row["base_roster"] != roster["base_roster"]
                    or row["training_roster"] != roster["training_roster"]
                    or [leg["arm"] for leg in row["legs"]] != list(ARMS)
                    or row["legs"][0]["preview"] != row["legs"][1]["preview"]
                    or row["scores"]
                    != [
                        0.5
                        if leg["winner"] is None
                        else float(leg["winner"] == spec["ladder_seat"])
                        for leg in row["legs"]
                    ]
                ):
                    raise ValueError("Matched pair identity or winner differs")
                if args.verify:
                    for leg in row["legs"]:
                        verify_leg(worker, model, games.team_order(ladder, roster, spec), spec, leg)
                    results.append(row)
                print(
                    f"{'verified' if args.verify else 'complete'} pair {i} {spec['style']} {row['scores']}",
                    flush=True,
                )
    if args.verify:
        if len(list(OUT.glob("pair-*.json"))) != 96:
            raise ValueError("Expected all 96 matched pairs")
        summary = summarize(results)
        save_json(OUT / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
