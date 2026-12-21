"""Compare different reply identities at the same eight-column search budget."""

from __future__ import annotations

import argparse
import fcntl
import json
from pathlib import Path
from unittest.mock import patch

import torch

from offline import v5_coverage_pool as pool
from offline import v5_coverage_pool_games as games
from offline import v5_full_game as base
from selfplay.v5_teacher import digest, json_digest, load_parent, save_json

OUT = pool.OUT / "diverse8"
REFERENCE = pool.OUT / "width24" / "plan.json"
ARMS = ("original", "diverse")


def check_audit(audit, width):
    if (
        width != base.BUDGET.actions
        or audit["opponent_width_requested"] != width
        or "selective_blend" in audit
        or audit.get("own_prior_cutoff", 0.01) != 0.01
    ):
        raise ValueError("Search differs from the matched eight-column treatment")


def configured_search(width):
    def search(*args, selective_blend, **kwargs):
        result, audit = games.search_public_rust(
            *args,
            **kwargs,
            opponent_actions=width if selective_blend else None,
            opponent_diversity=selective_blend,
            selective_blend=False,
            record_replies=True,
        )
        check_audit(audit, width)
        if audit["opponent_diversity"] != selective_blend:
            raise ValueError("Wrong diversity treatment")
        return result, audit

    return search


def convert_leg(leg, old, new):
    """The established replay harness calls the challenger 'wider'; publish its actual name."""
    return {
        **leg,
        "arm": new if leg["arm"] == old else leg["arm"],
        "steps": [
            [{**row, "mode": new if row["mode"] == old else row["mode"]} for row in group]
            for group in leg["steps"]
        ],
    }


def plan(rows):
    reference = json.loads(REFERENCE.read_text())
    current = games.plan(
        rows,
        argparse.Namespace(
            seed=reference["seed"], pairs=reference["pairs"], width=reference["width"]
        ),
    )
    if current != reference or reference["pairs"] != 96:
        raise ValueError(
            "Source, schedule, pool or checkpoint differs from the completed width24 comparison"
        )
    return {
        **reference,
        "width": 8,
        "treatments": {
            "original": {"opponent_actions": 8, "opponent_diversity": False},
            "diverse": {"opponent_actions": 8, "opponent_diversity": True},
        },
        "reference_plan_sha256": digest(REFERENCE),
        "sources": {
            **reference["sources"],
            str(Path(__file__).resolve().relative_to(Path.cwd())): digest(__file__),
        },
    }


def play_pair(worker, model, spec, roster, ladder):
    with patch.multiple(games, configured_search=configured_search, check_audit=check_audit):
        row = games.play_pair(worker, model, spec, roster, ladder, 8)
    row["legs"] = [convert_leg(leg, "wider", "diverse") for leg in row["legs"]]
    return row


def verify_leg(worker, model, teams, spec, leg):
    for group in leg["steps"]:
        for row in group:
            if row["search"] is not None:
                audit = row["search"]["audit"]
                check_audit(audit, 8)
                if audit["opponent_diversity"] != (row["mode"] == "diverse"):
                    raise ValueError("Recorded diversity treatment differs")
    harness_leg = convert_leg(leg, "diverse", "wider")
    with patch.object(games, "check_audit", check_audit):
        # Start tag is part of the engine protocol log. Match the recorded run's tag.
        games.verify_leg(
            worker,
            f"coverage-{spec['pair']}-{harness_leg['arm']}",
            model,
            teams,
            spec,
            harness_leg,
            8,
        )


def substitute_labels(value):
    if isinstance(value, dict):
        return {("diverse" if k == "wider" else k): substitute_labels(v) for k, v in value.items()}
    if isinstance(value, list):
        return [substitute_labels(v) for v in value]
    return value


def summarize(rows):
    harness_rows = [
        {**r, "legs": [convert_leg(leg, "diverse", "wider") for leg in r["legs"]]} for r in rows
    ]
    summary = substitute_labels(games.summarize(harness_rows))
    summary["outcomes"] = dict(
        improvements=sum(r["scores"][1] > r["scores"][0] for r in rows),
        losses=sum(r["scores"][1] < r["scores"][0] for r in rows),
        unchanged=sum(r["scores"][1] == r["scores"][0] for r in rows),
    )
    summary["coverage_by_phase"] = {}
    for arm in ARMS:
        replies = [
            reply
            for row in rows
            for leg in row["legs"]
            if leg["arm"] == arm
            for reply in leg["replies"]
        ]
        summary["coverage_by_phase"][arm] = {}
        for phase, group in (
            ("opening", [r for r in replies if r["turn"] == 1]),
            ("later", [r for r in replies if r["turn"] > 1]),
        ):
            summary["coverage_by_phase"][arm][phase] = dict(
                n=len(group),
                baseline=sum(r["covered"]["baseline"] for r in group),
                selected=sum(r["covered"]["selected"] for r in group),
                added=sum(r["covered"]["selected"] and not r["covered"]["baseline"] for r in group),
                lost=sum(r["covered"]["baseline"] and not r["covered"]["selected"] for r in group),
            )
    return summary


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
                raise ValueError("Frozen diverse-eight plan changed")
        elif args.verify:
            raise ValueError("Missing run plan")
        else:
            save_json(plan_file, expected)
    model = load_parent(base.CHECKPOINT)
    ladder = base.TEAM.read_text().strip()
    results = []
    with base.ReplicaRustWorker() as worker:
        for spec in expected["schedule"]:
            idx = spec["pair"]
            if not args.verify and idx % 2 != args.shard:
                continue
            path = OUT / f"pair-{idx:03d}.json"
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
                ):
                    raise ValueError("Pair identity mismatch")
                if (
                    [leg["arm"] for leg in row["legs"]] != list(ARMS)
                    or row["legs"][0]["preview"] != row["legs"][1]["preview"]
                    or row["scores"]
                    != [
                        0.5
                        if leg["winner"] is None
                        else float(leg["winner"] == spec["ladder_seat"])
                        for leg in row["legs"]
                    ]
                ):
                    raise ValueError("Pair outcomes mismatch")
                if args.verify:
                    for leg in row["legs"]:
                        verify_leg(worker, model, games.team_order(ladder, roster, spec), spec, leg)
                    results.append(row)
                print(
                    f"{'verified' if args.verify else 'complete'} pair {idx} {spec['style']} {row['scores']}",
                    flush=True,
                )
    if args.verify:
        if len(list(OUT.glob("pair-*.json"))) != expected["pairs"]:
            raise ValueError("Unexpected pair files")
        summary = summarize(results)
        save_json(OUT / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
