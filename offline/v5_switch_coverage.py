"""Does reserving one existing reply column for a forecast switch improve coverage?"""

from collections import Counter, defaultdict
from pathlib import Path
import json

import numpy as np

from offline.audit_ladder_decisions import matches
from offline.v5_switch_study import fit_logistic, predict_logistic, threshold

ROOT = Path("runs/v5_switch_study")


def forecasts():
    data = json.loads((ROOT / "rows.json").read_text())["rows"]
    folds = json.loads((ROOT / "report.json").read_text())["folds"]
    by_turn = defaultdict(dict)
    # Predict every occupied slot, including ambiguous outcomes, before joining replies.
    for fold in folds:
        opponents = set(fold["test_opponents"])
        train = [r for r in data if r["opponent"] not in opponents and r["label"] is not None]
        test = [r for r in data if r["opponent"] in opponents]
        x = np.array([r["features"] for r in train])
        y = np.array([r["label"] for r in train])
        model = fit_logistic(x, y)
        cutoff = threshold(y, predict_logistic(model, x))
        p = predict_logistic(model, np.array([r["features"] for r in test]))
        for row, score in zip(test, p, strict=True):
            if "out_of_fold" in row:
                assert abs(score - row["out_of_fold"]["public_features"]["p"]) < 1e-9
            if score >= cutoff:
                by_turn[row["battle_tag"], row["turn"]][row["slot"]] = score
    return by_turn


def reserve(selected, fetched, predictions):
    for slot in sorted(predictions, key=predictions.get, reverse=True):
        if any(reply[slot][0] == "switch" for reply in selected):
            continue
        alternative = next((reply for reply in fetched if reply[slot][0] == "switch"), None)
        if alternative is not None and len(selected) > 1:
            return selected[:-1] + [alternative]
    return selected


def evaluate(forecast, rows):
    counts = Counter()
    assert len(rows) == 798
    for r in rows:
        if r["status"] != "ok":
            continue
        predictions = forecast[r["battle_tag"], r["turn"]]
        original, proposed = [], []
        for w in r["worlds"]:
            if not w["used"]:
                continue
            baseline = w["selected"]
            modified = reserve(baseline, w["fetched"], predictions)
            assert len(baseline) == len(modified)
            counts["worlds"] += 1
            counts["changed"] += int(modified != baseline)
            original.extend(baseline)
            proposed.extend(modified)
        components = r["components"]
        for slots in [(0,), (1,), (0, 1)]:
            if any(components[i]["kind"] == "unknown" for i in slots):
                continue
            kind = "joint" if len(slots) == 2 else components[slots[0]]["kind"]

            def hit(choices):
                return any(
                    all(matches(components[i], reply[i]) for i in slots) for reply in choices
                )

            old, new = hit(original), hit(proposed)
            counts[kind] += 1
            counts[kind + "_old"] += int(old)
            counts[kind + "_new"] += int(new)
            counts[kind + "_added"] += int(new and not old)
            counts[kind + "_lost"] += int(old and not new)
    return counts


def main():
    rows = list(map(json.loads, Path("runs/v5_reply_study/rows.jsonl").read_text().splitlines()))
    by_turn = forecasts()
    # A control uses the unmodified head, with its own threshold fixed at one half.
    frozen = defaultdict(dict)
    for r in json.loads((ROOT / "rows.json").read_text())["rows"]:
        if r["frozen_probability"] >= 0.5:
            frozen[r["battle_tag"], r["turn"]][r["slot"]] = r["frozen_probability"]
    result = {k: evaluate(f, rows) for k, f in (("public", by_turn), ("frozen", frozen))}
    print(result)
    (ROOT / "coverage.json").write_text(json.dumps(result, indent=2) + "\n")


if __name__ == "__main__":
    main()
