"""Post-hoc diagnosis of the incumbent matrix on paired simulated replies. No training."""

from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np

from offline.v52_audit import interval
from offline.v5_midgame_report import identity

ROOT = Path("runs/v5_midgame/full")


def diagnose(rows):
    counts = defaultdict(int)
    gains = []
    groups = []
    for row in rows:
        report = row["searches"]["incumbent"]
        actions = report["mapped_actions"]
        if None in actions or len(set(actions)) != len(actions):
            raise ValueError("Incomplete row mapping")
        scores = np.array(report["values"]["equilibrium"])
        points = np.asarray(row["terminal"])[:, [row["candidates"].index(a) for a in actions]]
        # Estimate how stable a preference is when the same pair is scored twice.
        first, last = np.split(points, 2)
        for i, j in combinations(range(len(actions)), 2):
            a = first[:, i].mean() - first[:, j].mean()
            b = last[:, i].mean() - last[:, j].mean()
            counts["pairs"] += 1
            if a * b:
                counts["two_resolved"] += 1
                counts["same_direction"] += int(a * b > 0)
                if a * b > 0:
                    counts["stable_correct"] += int(a * (scores[i] - scores[j]) > 0)
        table = defaultdict(list)
        coarse = set()
        for world in report["worlds"]:
            for col, key in enumerate(world["columns"]):
                sig = world["signatures"][key]
                coarse.add(tuple(map(identity, sig)))
                table[tuple(map(tuple, sig))].append(
                    (world["weight"], np.array(world["matrix"])[:, col])
                )
        delta = []
        for observed, p in zip(row["opponent_reply_signatures"], points, strict=True):
            counts["replies"] += 1
            counts["coarse"] += int(tuple(map(identity, observed)) in coarse)
            hit = table.get(tuple(map(tuple, observed)))
            if not hit:
                delta.append(0.0)
                continue
            counts["exact"] += 1
            # Give the selector the realized public reply (including both targets) in hindsight.
            # Retain original weights among sampled worlds containing this exact order.
            weights, values = zip(*hit)
            choice = int(np.average(values, axis=0, weights=weights).argmax())
            default = int(scores.argmax())
            counts["changed"] += int(choice != default)
            delta.append(float(p[choice] - p[default]))
        groups.append(tuple(row["roster"]))
        gains.append(np.mean(delta))
    return dict(counts=dict(counts), hindsight_gain=interval(np.array(gains), groups))


if __name__ == "__main__":
    result = diagnose(json.loads((ROOT / "results.json").read_text())["rows"])
    print(result)
    (ROOT / "attribution.json").write_text(json.dumps(result, indent=2) + "\n")
