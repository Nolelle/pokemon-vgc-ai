"""Where in the game does the bot lose ground, against ordinary players in equal positions?

The judge's value is recalibrated on public games (chance of winning given value and turn).
A player of typical skill then keeps that chance on average from turn to turn. The bot's average
change per turn, on its own ranked games, is ground gained or lost against that standard.
"""

from __future__ import annotations

from collections import defaultdict
import json

import numpy as np

from offline import diag_public_report as pr
from offline import diag_rosters as dr
from offline import diag_skills as sk
from selfplay.v5_teacher import save_json

LAST = 8


def curves(rows):
    """Per-turn logistic recalibration; turns past LAST share one curve."""
    out = {}
    for t in range(1, LAST + 1):
        use = [r for r in rows if min(r[0], LAST) == t]
        v, y, elo = (np.array([r[i] for r in use]) for i in (1, 2, 3))
        x = np.stack([np.ones(len(v)), pr.logit(v), pr.logit(elo)], 1)
        out[t] = pr.fit(x, y, np.ones(len(v)), 0.1)
    return out


def chance(curve, turn, value, elo):
    b = curve[min(turn, LAST)]
    return float(1 / (1 + np.exp(-(b[0] + b[1] * pr.logit(value) + b[2] * pr.logit(elo)))))


def path(curve, turns, values, won, elo):
    """Chance at each turn, ending with the result."""
    keep = {t: chance(curve, t, v, elo) for t, v in zip(turns, values, strict=True)}
    return [(t, keep[t]) for t in sorted(keep)] + [(99, float(won))]


def main():
    public = [
        r
        for r in map(json.loads, (dr.OUT / "public.jsonl").read_text().splitlines())
        if "skip" not in r
    ]

    def elo(a, b):
        return 1 / (1 + 10 ** (((b or 0) - (a or 0)) / 400)) if a and b else 0.5

    flat = [
        (t, v, g["won"], elo(g["rating"], g["foe_rating"]))
        for g in public
        for t, v in zip(g["turns"], g["value"], strict=True)
    ]
    curve = curves(flat)
    ratings = {}
    for p in dr.LOGS:
        for r in map(json.loads, open(p)):
            ratings[r["battle_tag"]] = elo(r.get("rating"), r.get("opponent_rating"))
    weak = sk.weak_forms()
    games = {g["tag"]: g for g in dr.load_games()}
    ours = []
    for r in map(json.loads, (dr.OUT / "public_check.jsonl").read_text().splitlines()):
        if "skip" in r:
            continue
        turns = sorted(map(int, r["exact"]))
        ours.append(
            dict(
                account=r["account"],
                won=r["won"],
                weak=games[r["tag"]]["forms"] in weak,
                path=path(
                    curve, turns, [r["exact"][str(t)] for t in turns], r["won"], ratings[r["tag"]]
                ),
            )
        )
    theirs = [
        dict(
            account=g["me"],
            won=g["won"],
            weak=False,
            path=path(curve, g["turns"], g["value"], g["won"], elo(g["rating"], g["foe_rating"])),
        )
        for g in public
    ]
    out = dict(coefficients={t: [round(float(x), 3) for x in b] for t, b in curve.items()})
    big = defaultdict(int)
    for r in ours:
        big[r["account"]] += 1
    seen = defaultdict(int)
    capped = []
    for r in ours:
        seen[r["account"]] += 1
        if seen[r["account"]] <= 10:
            capped.append(r)
    for name, rows in (
        ("bot, all games", ours),
        ("bot, max 10 per account", capped),
        ("bot, hard teams", [r for r in ours if r["weak"]]),
        ("bot, other teams", [r for r in ours if not r["weak"]]),
        ("public players", theirs),
    ):
        table = dict(
            games=len(rows),
            start=round(float(np.mean([r["path"][0][1] for r in rows])), 3),
            real=round(float(np.mean([r["won"] for r in rows])), 3),
        )
        table["whole game"] = sk.interval(
            rows, lambda x: np.mean([r["won"] - r["path"][0][1] for r in x])
        )
        for lo, hi in ((1, 1), (2, 2), (3, 3), (4, 5), (6, 98)):

            def step(x, lo=lo, hi=hi):
                s = 0.0
                for r in x:
                    p = r["path"]
                    s += sum(b[1] - a[1] for a, b in zip(p, p[1:]) if lo <= a[0] <= hi)
                return s / len(x)

            table[f"during turn {lo}-{hi}"] = sk.interval(rows, step)
        out[name] = table
    save_json(dr.OUT / "leak.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
