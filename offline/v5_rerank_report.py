"""Compare the frozen primary reranker with prior scoring methods on the same outcomes."""

import json

import numpy as np

from offline.v52_audit import interval
from offline.v5_blend import load_results
from offline.v5_rerank import OUT, PROBE, PROBE_SEEDS
from selfplay.v5_teacher import save_json


def main():
    comparisons = (
        "learned",
        "equal_blend",
        "learned_blend",
        "expected",
        "equilibrium",
        "rich_linear",
    )
    samples = {name: [] for name in comparisons}
    groups = []
    for seed in PROBE_SEEDS:
        rows = load_results(PROBE / str(seed))
        choices = json.loads((OUT / f"choices_{seed}.json").read_text())["choices"]
        for row, c in zip(rows, choices, strict=True):
            scores = dict(zip(row["candidates"], np.mean(row["terminal"], axis=0), strict=True))
            groups.append(tuple(row["roster"]))
            for name in comparisons:
                samples[name].append(scores[c["primary"]] - scores[c[name]])
    result = {name: interval(values, groups) for name, values in samples.items()}
    save_json(OUT / "paired_comparisons.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
