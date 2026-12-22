"""Apply the verified five-game block runner to a balanced opponent-list comparison."""

import argparse
import json
import random
from pathlib import Path
from unittest.mock import patch

from ladder import v5_ablation_blocks as runner
from ladder.run_ladder import COVERAGE_ARMS

ROOT = runner.REPO / "runs/ladder-v5-coverage"
SEED = 2026122004
CONTROL = "reply8"
N = 100
BASE_IDENTITY = runner.identity
BASE_VERIFY = runner.verify_and_summarize


def schedule(candidate):
    if candidate not in COVERAGE_ARMS or candidate == CONTROL:
        raise ValueError("Expected a distinct candidate")
    cycles = [(CONTROL, candidate), (candidate, CONTROL)] * 10
    random.Random(SEED).shuffle(cycles)
    return tuple(arm for cycle in cycles for arm in cycle)


def validate(note, arm):
    audit = note["reply_audit"]
    if audit.get("cancelled") or audit.get("reviving_fallback"):
        return
    width, diverse = COVERAGE_ARMS[arm]
    cap = audit["opponent_width_effective"]
    worlds = audit["opponent_replies"]
    if (
        audit["opponent_width_requested"] != width
        or audit["opponent_diversity"] != diverse
        or (not note["budget_trimmed"] and cap != width)
        or not 1 <= cap <= width
        or not worlds
        or audit["opponent_columns"] != [len(w["selected"]) for w in worlds]
    ):
        raise ValueError("Reply search settings or column counts differ")
    for w in worlds:
        if not 1 <= len(w["selected"]) <= cap or len(w["baseline"]) > 8:
            raise ValueError("Unexpected candidate count")
        if arm == CONTROL and w["selected"] != w["baseline"]:
            raise ValueError("Control differs from its own shadow ranking")


def verify(records, campaign, runs, manifest):
    summary = BASE_VERIFY(records, campaign, runs, manifest)
    for i, r in enumerate(records):
        arm = runner.arm_at(i)
        for trace in json.loads(Path(r["trace_path"]).read_text()):
            note = trace["notes"].get("rust_decision")
            if note and note["mode"] == "rust-search":
                validate(note, arm)
    return summary


def identity(repo, runs):
    manifest = BASE_IDENTITY(repo, runs)
    manifest.pop("permutation_rounds")
    manifest.update(
        coverage_runner=runner.previous.sha(Path(__file__)),
        arms=runner.ARMS,
        rank_settings={a: list(COVERAGE_ARMS[a]) for a in runner.ARMS},
    )
    manifest["arms"] = list(manifest["arms"])
    return manifest


def campaign(candidate):
    return patch.multiple(
        runner,
        ARMS=(CONTROL, candidate),
        SCHEDULE=schedule(candidate),
        SCHEDULE_SEED=SEED,
        GAMES_PER_ARM=N,
        identity=identity,
        verify_and_summarize=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("candidate", choices=list(COVERAGE_ARMS)[1:])
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-blocks", type=int)
    args = parser.parse_args()
    if args.max_blocks is not None and args.max_blocks < 1:
        parser.error("Expected positive block limit")
    with campaign(args.candidate):
        runner.run(runner.REPO, runner.REPO / "runs", ROOT, args.dry_run, args.max_blocks)


if __name__ == "__main__":
    main()
