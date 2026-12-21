"""Independently compare payoff and pre-transform priors at identical paired roots."""

from collections import Counter
import json

import numpy as np

from offline import v5_diagnose_flat as flat
from selfplay.v5_teacher import save_json


def same_root(a, b):
    return all(
        a[key] == b[key]
        for key in (
            "turn",
            "sequence",
            "kind",
            "observation_sha256",
            "public_history_sha256",
            "legal_sha256",
            "search_seed",
            "selection_seed",
        )
    )


def solver_calls(leg):
    for group in leg["steps"]:
        for row in group:
            if row["search"] is not None:
                rec = row["search"]
                trace = rec["audit"].get("prior_transform")
                if trace is not None:
                    yield row, rec, trace


def verify_pair(row):
    counts = Counter()
    for leg in row["legs"]:
        for decision, record, trace in solver_calls(leg):
            counts["solver_calls"] += 1
            for world in trace["worlds"]:
                matrix = world["matrix"]
                if (
                    matrix["rows"] != record["actions"]
                    or matrix["shape"] != [len(record["actions"]), len(world["columns"])]
                    or len(bytes.fromhex(matrix["sha256"])) != 32
                ):
                    raise ValueError(
                        "Captured matrix shape or row identities differ from the actual result"
                    )
                counts["worlds"] += 1

    seat = row["spec"]["ladder_seat"]
    control, treatment = [
        {
            d["sequence"]: (d, record, trace)
            for d, record, trace in solver_calls(leg)
            if d["side"] == seat
        }
        for leg in row["legs"]
    ]
    for sequence, (a, aa, ac) in control.items():
        if sequence not in treatment:
            continue
        b, bb, bc = treatment[sequence]
        if not same_root(a, b):
            continue
        counts["matched_public_roots"] += 1
        if aa["audit"]["budget_trimmed"] or bb["audit"]["budget_trimmed"]:
            counts["matched_trimmed_roots"] += 1
            continue
        if ac["config"] != bc["config"] or len(ac["worlds"]) != len(bc["worlds"]):
            raise ValueError("Completed matched search budgets differ")
        for x, y in zip(ac["worlds"], bc["worlds"], strict=True):
            if any(x[key] != y[key] for key in ("matrix", "columns", "raw", "weight")):
                raise ValueError("Payoff, candidates or raw priors changed before the intervention")
        counts["matched_matrix_roots"] += 1
        counts["matched_matrix_worlds"] += len(ac["worlds"])
        counts["matched_root_policy_changed"] += not np.array_equal(
            aa["probabilities"], bb["probabilities"]
        )
        counts["matched_root_choice_changed"] += a["choice"] != b["choice"]
        if a["turn"] == 1:
            counts["opening_matrix_roots"] += 1
            counts["opening_choice_changed"] += a["choice"] != b["choice"]
    return counts


def main():
    counts = Counter()
    paths = sorted(flat.OUT.glob("pair-*.json"))
    if len(paths) != 96:
        raise ValueError("Expected 96 paired games")
    for path in paths:
        row = json.loads(path.read_text())
        counts.update(verify_pair(row))
    save_json(flat.OUT / "parity_summary.json", dict(counts))
    print(json.dumps(counts))


if __name__ == "__main__":
    main()
