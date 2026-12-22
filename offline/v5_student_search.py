"""Compare trained and original V5 using the same selective search and fixed parent preview."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch

from offline import v5_full_game as base
from selfplay.v5_teacher import load_live_rust_policy

ROOT = Path("runs/v5_scale")
STUDENT = ROOT / "student.pt"
TRAINING = ROOT / "training.json"
OUT = ROOT / "paired_search"
SEED = 106260000


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=range(4), default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    base.torch.set_num_threads(1)
    training = json.loads(TRAINING.read_text())
    trained = base.digest(STUDENT)
    if (
        trained != training["stats"]["student"]["sha256"]
        or training["plan"]["checkpoint"] != base.LADDER_SHA256
        or training["stats"]["student"]["steps"] != 8
        or training["stats"]["games"] != 512
    ):
        raise ValueError("Wrong student")
    student = load_live_rust_policy(STUDENT, device="cpu", auto_expand_dex=False).eval()
    if (student.arm_label, student.layers, student.move_scale, student.expects_context_obs) != (
        "C-student",
        6,
        0.1,
        True,
    ):
        raise ValueError("Unexpected student architecture")
    original_inputs, original_guard = base.inputs, base.guarded_choice
    original_search, original_verify = base.run_search, base.verify_leg

    def inputs(options):
        team, pool, plan = original_inputs(options)
        plan.update(
            student_sha256=trained,
            preview="parent",
            both_selective=True,
            selective_seat_role="student",
        )
        plan["sources"]["offline/v5_student_search.py"] = base.digest(__file__)
        plan["sources"][str(TRAINING)] = base.digest(TRAINING)
        return team, pool, plan

    def choose(game, side, parent, is_student, spec, sequence, clock):
        use_student = is_student and game.battle.request_kind(side) != "team_preview"
        model = student if use_student else parent
        row = original_guard(game, side, model, is_student, spec, sequence, clock)
        row["model_sha256"] = trained if use_student else base.LADDER_SHA256
        return row

    def search(game, side, model, is_student, search_seed, selection_seed):
        if (model is student) != is_student:
            raise ValueError("Wrong model at search")
        return original_search(game, side, model, True, search_seed, selection_seed)

    def verify(worker, tag, teams, spec, leg):
        original_verify(worker, tag, teams, spec, leg)
        for group in leg["steps"]:
            for row in group:
                expect_student = row["selective"] and row["kind"] != "team_preview"
                if row["model_sha256"] != (trained if expect_student else base.LADDER_SHA256):
                    raise ValueError("Wrong model in record")
                if row["search"] and not row["search"]["audit"].get("selective_blend"):
                    raise ValueError("Missing blend audit")

    with patch.multiple(
        base, inputs=inputs, guarded_choice=choose, run_search=search, verify_leg=verify
    ):
        base.main(
            [
                "--out",
                str(OUT),
                "--pairs",
                "96",
                "--seed",
                str(SEED),
                "--shards",
                "4",
                "--shard",
                str(args.shard),
            ]
            + (["--verify"] if args.verify else [])
        )


if __name__ == "__main__":
    main()
