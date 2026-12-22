"""Scale the qualified teacher to 512 fresh games using the pilot's matched eight updates."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from offline import v5_combined_student as arena
from selfplay import v5_combined_teacher as pilot
from selfplay import v5_teacher as t

OUT = Path("runs/v5_scale")
FULL = Path("runs/v5_full_game")
SEED = 103260000
COUNT = 64


def setup():
    train, plan = pilot.setup()
    full = json.loads((FULL / "plan.json").read_text())
    result = json.loads((FULL / "summary.json").read_text())
    if not (
        result["threshold_passed"]
        and result["approx_ci95"][0] > 0.5
        and result["games"] == 192
        and result["matchup_blocks"] == 48
        and result["plan_sha256"] == t.json_digest(full)
        and full["checkpoint_sha256"] == plan["checkpoint"]
        and full["budget"] == plan["budget"]
        and full["pool_sha256"] == plan["test"]
        and all(t.digest(path) == digest for path, digest in full["sources"].items())
    ):
        raise ValueError("Full game qualification or search identity mismatch")
    plan["sources"].update(full["sources"])
    for path in (Path(__file__), FULL / "summary.json", FULL / "plan.json"):
        plan["sources"][str(path)] = t.digest(path)
    plan.update(teacher="production-selective-blend", updates=8)
    return train, plan


def teacher(game, side, policy, rng):
    def search(*args, **kwargs):
        result, audit = pilot.selective.search.search_public_rust(
            *args, **kwargs, selective_blend=True
        )
        blend = audit["selective_blend"]
        if not audit.get("reviving_fallback") and (
            not blend["applied"]
            or blend["reason"] != "complete"
            or list(result.actions) != blend["shortlist"]
        ):
            raise ValueError("Incomplete teacher")
        return result, audit

    with patch.object(pilot.data, "search_public_rust", search):
        return pilot.BASE_SEARCH(game, side, policy, rng)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("operation", choices=("label", "fit", "evaluate", "verify"))
    parser.add_argument("--worker", type=int, choices=range(4), default=0)
    args = parser.parse_args()
    with (
        patch.multiple(pilot, OUT=OUT, COUNT=COUNT, SEED=SEED, teacher_search=teacher),
        patch.multiple(arena, OUT=OUT, SEED=SEED + 1000000, setup=setup),
    ):
        train, plan = setup()
        if args.operation == "label":
            parent = t.load_parent(pilot.mid.CHECKPOINT)
            for i in range(args.worker, COUNT, 4):
                pilot.label(i, train, plan, parent)
        elif args.operation == "fit":
            pilot.fit(train, plan)
        elif args.operation == "evaluate":
            arena.evaluate(arena.MATCHES[args.worker])
        else:
            report = {}
            reference = None
            for match in arena.MATCHES:
                stats, schedule = arena.evaluate(match, verify=True)
                if reference is not None and reference != schedule:
                    raise ValueError("Evaluation draws differ")
                reference = schedule
                report["_vs_".join(match)] = stats
            t.save_json(OUT / "evaluation.json", report)


if __name__ == "__main__":
    main()
