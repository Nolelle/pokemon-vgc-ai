"""Recompute every score from seat winners and pair the frozen-opponent contrasts."""

from collections import defaultdict
import json
from math import sqrt
from statistics import mean
from pathlib import Path

from offline.v5_followup import OUT, MATCHES, SEEDS, STEPS, digest
from offline.arena_v51 import _summary, pools, roster, CHAMP, MANIFEST


def summarize(groups):
    values = [x for g in groups for _, x in g]
    score = mean(values)
    clusters = defaultdict(float)
    for group in groups:
        for key, x in group:
            clusters[key] += x - score
    n = len(clusters)
    half = 1.96 * sqrt(sum(x * x for x in clusters.values()) * n / (n - 1)) / len(values)
    return [mean(x for _, x in group) for group in groups] + [score, score - half, score + half]


def main():
    plan = OUT / "plan.json"
    rosters = [roster(t) for t, _ in pools()["test"]]
    tables = {}
    schedules = {}
    for a, b in MATCHES:
        groups = []
        for seed in SEEDS:
            entry = json.loads((OUT / f"{seed}_{a}_{b}.json").read_text())
            assert entry["identity"] == dict(seed=seed, match=[a, b], plan=digest(plan))
            r = entry["result"]
            assert (r["manifest"], r["preview_checkpoint"], r["source"]) == (
                digest(MANIFEST),
                digest(CHAMP),
                digest(Path("offline/arena_v51.py")),
            )
            rows = r["results"]
            assert r["seed"] == seed + 80000 and len(rows) == 1024
            schedule = [(x["pair"], x["teams"], x["preview"], x["simulator_seed"]) for x in rows]
            assert schedules.setdefault(seed, schedule) == schedule
            for k, v in _summary(rows, rosters).items():
                assert r[k] == v
            groups.append(
                [(tuple(sorted(rosters[i] for i in x["teams"])), x["score"]) for x in rows]
            )
        tables[a + "_" + b] = groups
    for arm in "AC":
        for n in STEPS[:-1]:
            tables[f"{arm}_gain_over_{n}"] = [
                [(k, x - y) for (k, x), (_, y) in zip(late, early, strict=True)]
                for late, early in zip(
                    tables[f"{arm}1500_champ"], tables[f"{arm}{n}_champ"], strict=True
                )
            ]
    result = {label: summarize(groups) for label, groups in tables.items()}
    for label, values in result.items():
        print(label, *[f"{v * 100:.2f}" for v in values])
    (OUT / "scores.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
