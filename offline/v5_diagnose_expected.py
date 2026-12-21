"""Matched pure expected-payoff search versus incumbent half-worst-case search."""

from __future__ import annotations

from pathlib import Path
from unittest.mock import patch

from offline import v5_coverage_diverse as previous
from offline import v5_coverage_pool_games as games
from offline import v5_full_game as base
from selfplay.v5_teacher import digest

OUT = Path("runs/v5_diagnose_expected")
ARMS = ("original", "expected")
reference_plan = previous.plan
reference_summary = previous.summarize


def configured_search(width):
    def search(*args, selective_blend, **kwargs):
        weight = 0.0 if selective_blend else 0.5
        result, audit = games.search_public_rust(
            *args,
            **kwargs,
            worst_case_weight=weight,
            selective_blend=False,
            opponent_diversity=False,
            record_replies=True,
        )
        games.check_audit(audit, width)
        # Store the argument actually passed to the frozen production search.
        audit["worst_case_weight"] = weight
        return result, audit

    return search


def plan(rows):
    expected = reference_plan(rows)
    expected["treatments"] = {
        "original": {"opponent_actions": 8, "opponent_diversity": False, "worst_case_weight": 0.5},
        "expected": {"opponent_actions": 8, "opponent_diversity": False, "worst_case_weight": 0.0},
    }
    expected["sources"][str(Path(__file__).resolve().relative_to(Path.cwd()))] = digest(__file__)
    return expected


def play_pair(worker, model, spec, roster, ladder):
    with patch.object(games, "configured_search", configured_search):
        row = games.play_pair(worker, model, spec, roster, ladder, base.BUDGET.actions)
    row["legs"] = [previous.convert_leg(leg, "wider", "expected") for leg in row["legs"]]
    return row


def verify_leg(worker, model, teams, spec, leg):
    for group in leg["steps"]:
        for row in group:
            if row["search"] is not None:
                audit = row["search"]["audit"]
                games.check_audit(audit, base.BUDGET.actions)
                if audit["worst_case_weight"] != (0.0 if row["mode"] == "expected" else 0.5):
                    raise ValueError("Recorded payoff treatment differs")
    converted = previous.convert_leg(leg, "expected", "wider")
    games.verify_leg(
        worker,
        f"coverage-{spec['pair']}-{converted['arm']}",
        model,
        teams,
        spec,
        converted,
        base.BUDGET.actions,
    )


def substitute_keys(value):
    if isinstance(value, dict):
        return {("expected" if k == "diverse" else k): substitute_keys(v) for k, v in value.items()}
    return value


def summarize(rows):
    translated = [
        {**r, "legs": [previous.convert_leg(leg, "expected", "diverse") for leg in r["legs"]]}
        for r in rows
    ]
    with patch.object(previous, "ARMS", ("original", "diverse")):
        result = reference_summary(translated)
    return substitute_keys(result)


def main():
    # Reuse the verified supplemental experiment's pair persistence and verification loop.
    with patch.multiple(
        previous,
        OUT=OUT,
        ARMS=ARMS,
        plan=plan,
        play_pair=play_pair,
        verify_leg=verify_leg,
        summarize=summarize,
    ):
        previous.main()


if __name__ == "__main__":
    main()
