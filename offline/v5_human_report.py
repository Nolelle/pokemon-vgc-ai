"""Compare fixed held-out predictions using paired opponent-clustered intervals."""

import json

from offline.v52_audit import interval
from offline.v5_human import OUT
from selfplay.v5_teacher import save_json


def main():
    comparisons = {}
    for population in ("nonbot", "all"):
        rows = json.loads((OUT / f"predictions_{population}.json").read_text())
        result = {}
        for a, b, metric, complete in (
            ("joint_top", "temperature_top", "nll", False),
            ("joint_top", "temperature_top", "brier", True),
            ("joint_diverse", "prior_diverse", "coverage", True),
            ("joint_top", "prior_top", "world_coverage", True),
        ):
            chosen = [r for r in rows if not complete or len(r["known"]) == 2]
            result[f"{a}_vs_{b}_{metric}"] = interval(
                [float(r["methods"][a][metric]) - float(r["methods"][b][metric]) for r in chosen],
                [r["opponent"] for r in chosen],
            )
        comparisons[population] = result
    save_json(OUT / "paired_comparisons.json", comparisons)
    print(json.dumps(comparisons, indent=2))


if __name__ == "__main__":
    main()
