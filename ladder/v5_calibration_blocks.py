"""Apply the verified five-game block runner to four balanced V5 calibration settings."""

import argparse
import json
import random
import math
from pathlib import Path
from unittest.mock import patch

from ladder import v5_ablation_blocks as runner
from ladder.run_ladder import CALIBRATION_ARMS

ROOT = runner.REPO / "runs/ladder-v5-calibration"
SEED = 2026122101
ARMS = tuple(CALIBRATION_ARMS)
CONTROL = ARMS[0]
N = 100
BASE_IDENTITY = runner.identity
BASE_VERIFY = runner.verify_and_summarize


def schedule():
    """Randomly relabel five Williams squares, then shuffle the 20 cycles."""
    rng = random.Random(SEED)
    cycles = []
    for _ in range(5):
        labels = rng.sample(ARMS, 4)
        cycles.extend(tuple(labels[(i + j) % 4] for j in (0, 1, 3, 2)) for i in range(4))
    rng.shuffle(cycles)
    return tuple(a for cycle in cycles for a in cycle)


def validate(note, arm):
    audit = note["reply_audit"]
    if audit.get("cancelled") or audit.get("reviving_fallback"):
        return
    width, exponent, adaptive = CALIBRATION_ARMS[arm]
    cap = audit["opponent_width_effective"]
    worlds = audit["opponent_replies"]
    if (
        audit["opponent_width_requested"] != width
        or audit["opponent_diversity"]
        or audit["opponent_exponent"] != exponent
        or audit["adaptive_risk"] != adaptive
        or (not note["budget_trimmed"] and cap != width)
        or not 1 <= cap <= width
        or not worlds
        or audit["opponent_columns"] != [len(w["selected"]) for w in worlds]
    ):
        raise ValueError("Reply search settings or column counts differ")
    for w in worlds:
        if not 1 <= len(w["selected"]) <= cap or len(w["baseline"]) > 8:
            raise ValueError("Unexpected candidate count")
        if width == 8 and cap == 8 and w["selected"] != w["baseline"]:
            raise ValueError("Control differs from its own shadow ranking")

        for key in ("raw_prior", "applied_prior"):
            p = w[key]
            if (
                len(p) != len(w["selected"])
                or not math.isclose(sum(p), 1, abs_tol=1e-6)
                or not all(0 <= x <= 1 for x in p)
            ):
                raise ValueError("Invalid forecast")
        powered = [x**exponent for x in w["raw_prior"]]
        total = sum(powered)
        if not all(
            math.isclose(x / total, y, abs_tol=1e-7)
            for x, y in zip(powered, w["applied_prior"], strict=True)
        ):
            raise ValueError("Applied forecast does not match frozen exponent")
    risk = sum(w["weight"] * (1 - max(w["applied_prior"])) for w in worlds)
    expected = risk / sum(w["weight"] for w in worlds) if adaptive else 0.5
    if not math.isclose(expected, audit["effective_worst_case_weight"], abs_tol=1e-6):
        raise ValueError("Wrong solver weight")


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
        calibration_runner=runner.previous.sha(Path(__file__)),
        arms=runner.ARMS,
        rank_settings={a: list(CALIBRATION_ARMS[a]) for a in runner.ARMS},
    )
    manifest["arms"] = list(manifest["arms"])
    return manifest


def campaign():
    return patch.multiple(
        runner,
        ARMS=ARMS,
        SCHEDULE=schedule(),
        SCHEDULE_SEED=SEED,
        GAMES_PER_ARM=N,
        identity=identity,
        verify_and_summarize=verify,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-blocks", type=int)
    args = parser.parse_args()
    if args.max_blocks is not None and args.max_blocks < 1:
        parser.error("Expected positive block limit")
    with campaign():
        runner.run(runner.REPO, runner.REPO / "runs", ROOT, args.dry_run, args.max_blocks)


if __name__ == "__main__":
    main()
