"""Paired, roster-clustered comparison of the fixed search finalists."""

import json
from statistics import NormalDist

import numpy as np

from offline.v5_combined import OUT, BASE, KEYS, score
from selfplay.v5_teacher import save_json


def rows_for(tag):
    return [
        row
        for i in range(4)
        for row in json.loads((OUT / tag / str(i) / "results.json").read_text())["rows"]
    ]


def with_early_rule(rows):
    out = []
    for r in rows:
        early = r["realized_turn"] in (2, 3)
        # Select before measuring outcomes. The ordinary search stays unchanged late.
        chosen = r["searches"]["10xfull" if early else BASE]
        out.append(dict(r, searches={**r["searches"], "early": chosen}))
    return out


def evaluate(rows):
    data = {}
    for limit in (10, 11.6, 999):
        results = score(rows, KEYS, limit)
        from offline.v5_adaptive import evaluate as fixed

        results["early"] = fixed(with_early_rule(rows), [BASE, "early"], limit)["early"]
        for r in results.values():
            diff = r["diff"]
            half = NormalDist().inv_cdf(1 - 0.05 / 8) * (diff["ci95"][1] - diff["gain"]) / 1.96
            r["adjusted"] = [diff["gain"] - half, diff["gain"] + half]
        data[str(limit)] = results
    return data


def main():
    screen = rows_for("screen")
    seeds = {r["game_seed"] for r in screen}
    seen = {r["obs_sha256"] for r in screen}
    all_rows, unique = [], []
    panels = {}
    for seed in (82260000, 83260000, 84260000, 85260000):
        rows = rows_for(str(seed))
        if len(rows) != 192:
            raise ValueError("Incomplete panel")
        for r in rows:
            if r["game_seed"] in seeds:
                raise ValueError("Reused seed")
            seeds.add(r["game_seed"])
            if r["obs_sha256"] not in seen:
                unique.append(r)
            seen.add(r["obs_sha256"])
        panels[seed] = evaluate(rows)
        all_rows.extend(rows)
    result = evaluate(all_rows)
    verify = json.loads((OUT / "confirmation.json").read_text())
    for key in KEYS:
        if verify["10"][key]["diff"] != result["10"][key]["diff"]:
            raise ValueError("Confirmation drift")
    result.update(panels=panels, unique=evaluate(unique))
    result["qualified"] = [
        k
        for k in ("early", "10xblend")
        if result["10"][k]["diff"]["gain"] >= 0.005 and result["10"][k]["adjusted"][0] > 0
    ]
    save_json(OUT / "finalists.json", result)
    for k, v in result["10"].items():
        print(
            k,
            round(v["score"] * 100, 3),
            np.round(100 * np.array([v["diff"]["gain"], *v["adjusted"]]), 3),
            v["changed"],
        )
    print("Qualified", result["qualified"])


if __name__ == "__main__":
    main()
