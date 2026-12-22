"""Is the bot predictable? First meetings against rematches in the saved ranked games."""

from __future__ import annotations

from collections import defaultdict
import json

import numpy as np

from offline import diag_games as dg
from offline import diag_rosters as dr
from selfplay.v5_teacher import save_json

BANDS = ((1, 1), (2, 3), (4, 8), (9, 999))


def cluster_interval(values, accounts, draws=4000):
    """Mean of per-series values, resampling accounts."""
    groups = defaultdict(list)
    for v, a in zip(values, accounts, strict=True):
        groups[a].append(v)
    groups = [np.array(g) for g in groups.values()]
    rng = np.random.default_rng(5)
    means = [
        np.concatenate([groups[i] for i in rng.integers(len(groups), size=len(groups))]).mean()
        for _ in range(draws)
    ]
    return [round(float(x), 3) for x in (np.mean(values), *np.quantile(means, [0.025, 0.975]))]


def within_slope(series, transform=np.log2):
    """Change in win chance per doubling of meetings, comparing each series only with itself."""
    top = bottom = 0.0
    for wins in series:
        x = transform(np.arange(1, len(wins) + 1))
        x = x - x.mean()
        y = np.array(wins, float)
        top += (x * (y - y.mean())).sum()
        bottom += (x * x).sum()
    return top / bottom


def slope_test(series, accounts, draws=4000):
    """Slope, account-resampled interval, and a shuffle test (order within a series is random)."""
    rng = np.random.default_rng(6)
    groups = defaultdict(list)
    for s, a in zip(series, accounts, strict=True):
        groups[a].append(s)
    groups = list(groups.values())
    boot = [
        within_slope([s for i in rng.integers(len(groups), size=len(groups)) for s in groups[i]])
        for _ in range(draws)
    ]
    seen = within_slope(series)
    null = [within_slope([rng.permutation(s) for s in series]) for _ in range(draws)]
    return dict(
        slope=[round(float(v), 3) for v in (seen, *np.quantile(boot, [0.025, 0.975]))],
        shuffle_p=round(float(np.mean(np.abs(null) >= abs(seen))), 3),
    )


def main():
    games = [g for g in dr.load_games() if g["v5"]]
    rostered = {tuple(r["forms"]): r for r in dr.load()}
    for unit in ("account and team", "account"):
        pairs = defaultdict(list)
        for g in games:
            a = g["account"].lower()
            pairs[(a, g["forms"]) if unit == "account and team" else (a,)].append(g)
        many = {k: v for k, v in pairs.items() if len(v) > 1}
        out = dict(series=len(pairs), repeated=len(many), games=sum(map(len, many.values())))
        diff = [np.mean([g["won"] for g in v[1:]]) - v[0]["won"] for v in many.values()]
        out["later_minus_first"] = cluster_interval(diff, [k[0] for k in many])
        long = {k: v for k, v in pairs.items() if len(v) >= 6}
        halves = [
            np.mean([g["won"] for g in v[len(v) // 2 :]])
            - np.mean([g["won"] for g in v[: len(v) // 2]])
            for v in long.values()
        ]
        out["second_half_minus_first_half"] = [
            len(long),
            cluster_interval(halves, [k[0] for k in long]),
        ]
        out["trend"] = slope_test(
            [[g["won"] for g in v] for v in many.values()], [k[0] for k in many]
        )
        no_big = {k: v for k, v in many.items() if len(v) < 60}
        out["trend_without_longest_series"] = slope_test(
            [[g["won"] for g in v] for v in no_big.values()], [k[0] for k in no_big]
        )
        for a, b in BANDS:
            rows = [g["won"] for v in pairs.values() for i, g in enumerate(v, 1) if a <= i <= b]
            out[f"meetings {a}-{b}"] = [len(rows), round(float(np.mean(rows)), 3)]
        print(unit, json.dumps(out, indent=1))
        save_json(dr.OUT / f"rematch_{unit.replace(' ', '_')}.json", out)
        if unit != "account and team":
            continue
        # Same person, familiar bot: does a team we have not seen before do as well?
        met, fresh, known = defaultdict(int), [], []
        used = set()
        for g in games:
            a = g["account"].lower()
            if (a, g["forms"]) not in used:
                (known if met[a] >= 5 else fresh if met[a] == 0 else []).append(g["won"])
            used.add((a, g["forms"]))
            met[a] += 1
        print(
            "new team: first ever meeting",
            len(fresh),
            np.mean(fresh),
            "| after 5+",
            len(known),
            np.mean(known),
        )
        for (_, forms), v in sorted(long.items(), key=lambda kv: -len(kv[1]))[:12]:
            chunks = np.array_split(np.arange(len(v)), 4)
            leads = [v[i]["opening"] and tuple(sorted(v[i]["opening"][:2])) for i in range(len(v))]
            common = max(set(leads), key=leads.count)
            first = []
            for g in v:
                us = "p1" if g["side"] == "p2" else "p2"
                first.append(tuple(a[:3] for a in dg.recorded_first(g["messages"], us)))
            print(
                len(v),
                "weak" if rostered.get(forms, {}).get("weak") else "    ",
                "wins by quarter",
                [f"{sum(v[i]['won'] for i in c)}/{len(c)}" for c in chunks],
                "top lead share",
                [round(np.mean([leads[i] == common for i in c]), 2) for c in chunks],
                common,
                "our most common first turn",
                round(max(map(first.count, first)) / len(first), 2),
            )


if __name__ == "__main__":
    main()
