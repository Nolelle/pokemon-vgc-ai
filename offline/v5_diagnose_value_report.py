"""Clustered uncertainty for value-accuracy contrasts on frozen prediction rows."""

from __future__ import annotations

from collections import Counter
import json

import numpy as np

from offline.v5_diagnose_value import OUT, auc
from selfplay.v5_teacher import json_digest, save_json


def contrasts(rows):
    """One bootstrap resamples all games and decisions in each shared cluster."""
    names = sorted({row["cluster"] for row in rows})
    groups = {name: i for i, name in enumerate(names)}
    cluster = np.array([groups[row["cluster"]] for row in rows])
    weight = Counter(row["game"] for row in rows)
    weights = np.array([1 / weight[row["game"]] for row in rows])
    preds = np.array([row["prediction"] for row in rows])
    labels = np.array([row["outcome"] for row in rows])
    hp = np.array(
        [
            row["public_hp_prediction"] if row["public_hp_prediction"] is not None else np.nan
            for row in rows
        ]
    )
    brier = (preds - labels) ** 2
    hp_brier = (hp - labels) ** 2
    arm_masks = [np.array([row["arm"] == arm for row in rows]) for arm in ("original", "wider")]
    hp_mask = np.isfinite(hp)

    def evaluate(w):
        hp_gap = (
            np.average((brier - hp_brier)[hp_mask], weights=w[hp_mask])
            if w[hp_mask].sum()
            else None
        )
        bs = [np.average(brier[m], weights=w[m]) if w[m].sum() else None for m in arm_masks]
        au = [auc(preds[m], labels[m], w[m]) if w[m].sum() else None for m in arm_masks]
        return (
            hp_gap,
            bs[1] - bs[0] if None not in bs else None,
            au[1] - au[0] if None not in au else None,
        )

    point = evaluate(weights)
    keys = ("raw_minus_public_hp_brier", "wider_minus_original_brier", "wider_minus_original_auc")
    rng = np.random.default_rng(20261220)
    draws = rng.multinomial(len(names), [1 / len(names)] * len(names), size=5000)
    estimates = list(zip(*(evaluate(weights * count[cluster]) for count in draws), strict=True))
    return {
        key: dict(
            estimate=p,
            ci95=np.quantile([x for x in values if x is not None], [0.025, 0.975]).tolist(),
        )
        for key, p, values in zip(keys, point, estimates, strict=True)
    }


def main():
    rows = json.loads((OUT / "rows.json").read_text())
    report = {"rows_sha256": json_digest(rows)}
    for dataset in ("rated", "offline"):
        regular = [
            row
            for row in rows
            if row["dataset"] == dataset and row["phase"] == "move" and row["first_at_turn"]
        ]
        report[dataset] = {
            "all_regular": contrasts(regular),
            "opening": contrasts([r for r in regular if r["turn"] == 1]),
            "before_final_two_requests": contrasts(
                [r for r in regular if r["regular_requests_after"] >= 2]
            ),
        }
    save_json(OUT / "contrasts.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
