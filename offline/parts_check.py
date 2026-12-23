"""Which hidden detail is worth guessing better: moves, items, abilities or stats?

Reuses the positions of offline.four_check. The search is told one real detail at a time, from the
same seed, and compared with its recorded choice on today's guesses. Offline scoring only.

python -m offline.parts_check --positions 2000 --pool ladder
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import get_context
from pathlib import Path
import traceback
from unittest.mock import patch

import numpy as np
import torch

from offline import four_check as fc
from selfplay.train_v5_campaign import readiness

PARTS = ("moves", "item", "ability", "stats")
OUT = Path("runs/forecast_check/parts")


def told(h, part, sets, stats):
    """Belief h with the opponent's real value of one kind of detail."""
    if part == "stats":
        return dataclasses.replace(h, spreads=stats)
    mixed = {k: dict((h.sets or {}).get(k) or {}, **{part: v[part]}) for k, v in sets.items()}
    return dataclasses.replace(h, sets=mixed)


@torch.no_grad()
def position(job):
    index, before, check = job
    try:
        model, teams = fc._STATE["model"], fc._STATE["teams"]
        game, side, turn, pair, orders = fc.reach(index, model, teams)
        try:
            row = dict(index=index, turn=turn, teams=[int(pair[side]), int(pair[1 - side])])
            if row["teams"] != before["teams"]:
                raise ValueError("Not the recorded position")
            seed = fc.SEED + index + 10**7
            guess = before["picks"]["guess"]
            if check and fc.choose(game, side, model, seed) != guess:
                raise ValueError("The recorded choice did not repeat")
            sets, stats, _ = fc.real_details(teams[pair[1 - side]], orders[1 - side])
            mirror = game.mirror[side]
            guesses = mirror.hypotheses
            picks = {"guess": guess}
            for part in PARTS:

                def real(*args, part=part, **kwargs):
                    return [told(h, part, sets, stats) for h in guesses(*args, **kwargs)]

                with patch.object(mirror, "hypotheses", real):
                    picks[part] = fc.choose(game, side, model, seed)
            if None in picks.values():
                return dict(row, skipped=True)
            distinct = set(picks.values())
            won = {
                w: fc.finish(game.battle, side, w, model, seed + 10**7)
                for w in (distinct if len(distinct) > 1 else ())
            }
            gain = {p: float((won[picks[p]] - won[guess]).mean()) if won else 0.0 for p in PARTS}
            return dict(
                row, picks=picks, gain=gain | {k: before["gain"][k] for k in ("four", "all")}
            )
        finally:
            game.close()
    except Exception:
        return dict(index=index, error=traceback.format_exc())


def draws(rows, part, count=8000):
    """The mean gain and team-resampled means, in points."""
    points = 100 * np.array([r["gain"][part] for r in rows])
    teams = np.array([r["teams"] for r in rows])
    n = teams.max() + 1
    pick = np.random.default_rng(9).multinomial(n, np.full(n, 1 / n), size=count)
    weight = pick[:, teams[:, 0]] * pick[:, teams[:, 1]]
    return points.mean(), weight @ points / weight.sum(1)


def report(pools):
    """Each pool, and the pools averaged with equal weight."""
    out = {}
    for part in (*PARTS, "four", "all"):
        got = {k: draws(rows, part) for k, rows in pools.items()}
        got["both"] = tuple(sum(v[i] for v in got.values()) / len(got) for i in (0, 1))
        out[part] = {
            k: dict(
                gain=round(float(mean), 2),
                range95=np.quantile(d, [0.025, 0.975]).round(2).tolist(),
                range9875=np.quantile(d, [0.00625, 0.99375]).round(2).tolist(),
            )
            for k, (mean, d) in got.items()
        }
        if part in PARTS:
            out[part]["changed"] = [
                round(float(np.mean([r["picks"][part] != r["picks"]["guess"] for r in rows])), 3)
                for rows in pools.values()
            ]
    return out


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=2000)
    p.add_argument("--pools", nargs="+", default=["ladder", "sheets"])
    p.add_argument("--check", action="store_true", help="recompute the recorded choice too")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    readiness()
    a.out.mkdir(parents=True, exist_ok=True)
    pools = {}
    for pool in a.pools:
        before = {
            r["index"]: r
            for r in map(json.loads, (fc.OUT / f"{pool}.jsonl").read_text().splitlines())
            if "gain" in r
        }
        path = a.out / f"{pool}.jsonl"
        rows = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
        have = {r["index"] for r in rows}
        left = [
            (i, before[i], a.check) for i in sorted(before) if i < a.positions and i not in have
        ]
        with get_context("spawn").Pool(4, fc._init, (pool,)) as workers, path.open("a") as f:
            for r in workers.imap_unordered(position, left):
                rows.append(r)
                f.write(json.dumps(r) + "\n")
                f.flush()
        pools[pool] = sorted((r for r in rows if "gain" in r), key=lambda r: r["index"])
        print(pool, "used", len(pools[pool]), "of", len(rows))
        print([r["error"][-300:] for r in rows if "error" in r][:5])
    print(json.dumps(report(pools), indent=1))


if __name__ == "__main__":
    main()
