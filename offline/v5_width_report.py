"""Aggregate independently verified width trials, grouping both seeds and turns by roster."""

import json

import numpy as np

from offline.v5_adaptive import evaluate
from offline.v5_width import OUT
from selfplay.v5_teacher import save_json

PANELS = (62260000, 63260000, 64260000, 65260000)
ARMS = ["10x4", "full8"]


def read_rows(tag):
    return [
        r
        for i in range(4)
        for r in json.loads((OUT / tag / str(i) / "results.json").read_text())["rows"]
    ]


def main():
    screen = read_rows("screen")
    seeds = {r["game_seed"] for r in screen}
    obs = {r["obs_sha256"] for r in screen}
    keep = []
    pooled = []
    branches = 0
    for seed in PANELS:
        tag = f"confirm{seed}"
        verified = json.loads((OUT / tag / "summary.json").read_text())
        rows = read_rows(tag)
        if len(rows) != 192 or evaluate(rows, ARMS, 10) != verified["10"]:
            raise ValueError("Verified results changed")
        branches += verified["counts"]["branches"]
        for r in rows:
            if r["game_seed"] in seeds:
                raise ValueError("Repeated game seed")
            if r["obs_sha256"] not in obs:
                keep.append(r)
            obs.add(r["obs_sha256"])
            seeds.add(r["game_seed"])
            pooled.append(r)
    result = {str(t): evaluate(pooled, ARMS, t) for t in (10, 11.6, 999)}
    result["unique"] = evaluate(keep, ARMS, 10)
    result["branches"] = branches
    result["new_moves"] = sum(
        r["searches"]["full8"]["choice"] not in r["searches"]["10x4"]["mapped"] for r in pooled
    )
    result["own_width"] = {
        k: float(np.mean([len(r["searches"][k]["mapped"]) for r in pooled])) for k in ARMS
    }
    nominee = result["10"]["full8"]
    result["qualified"] = bool(nominee["diff"]["gain"] >= 0.005 and nominee["adjusted"][0] > 0)
    save_json(OUT / "pooled.json", result)
    print(
        json.dumps(
            {k: result[k] for k in ("10", "branches", "new_moves", "own_width", "qualified")},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
