"""Does V5 C learn better when its shared body learns five times faster? Marks: docs/learning_rate_trial.md.

python -m offline.trial_rate train --rate 5e-5 --seed 97000000 [--games 100000]
python -m offline.trial_rate score
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from multiprocessing import get_context
from pathlib import Path

import numpy as np
import torch

from offline import trial_eval as te
from offline import trial_general as tg
from selfplay import train_v5_big as big
from selfplay import trial_practice as tp
from selfplay.train_v5_campaign import readiness
from selfplay.v5_teacher import save_json

ROOT = Path("runs/rate_trial")
RATES, SEEDS = ("1e-05", "5e-05"), (97_000_000, 98_000_000)
FIRST, SIZE, TOTAL = 97_600_000, 100, 3000


def folder(rate):
    return ROOT / f"rate_{float(rate):.0e}"


def train(rate, seed, games, mode):
    readiness()
    torch.set_num_threads(1)
    restore, update = big.restore, big.update

    def set_rate(model, opt, state):
        restore(model, opt, state)
        body = {id(p) for p in model.base.parameters()}
        if {id(p) for p in opt.param_groups[0]["params"]} != body:
            raise ValueError("The first parameter group is no longer the shared body")
        opt.param_groups[0]["lr"] = rate

    def checked(model, opt, *args, **kwargs):
        rates = [g["lr"] for g in opt.param_groups]
        if rates[0] != rate:
            raise ValueError(f"The body would learn at {rates[0]}, not {rate}")
        return dict(update(model, opt, *args, **kwargs), rates=rates)

    big.restore, big.update = set_rate, checked
    big.train("configs/v5_big.json", "normal", seed, games, mode, root=folder(rate))


def play(job):
    path, foe, block = job
    for p in (path, foe):
        if p not in te._CACHE:
            te._CACHE[p] = tp.load(p, "cpu")[0].requires_grad_(False)
    rows = [(t, 1.0) for t in tg.teams()]
    _, pv = tp.collect(
        te._CACHE[path], rows, None, SIZE, FIRST + block, "cpu", opponent=te._CACHE[foe]
    )
    return path, foe, block, ((pv["target"] + 1) / 2).tolist()


def score(games):
    path = {(r, s): folder(r) / f"normal_{s}" / f"policy_{games}.pt" for r in RATES for s in SEEDS}
    slow, fast = ([path[r, s] for s in SEEDS] for r in RATES)
    pairs = [(f, s) for f in fast for s in slow]
    pairs += [(p, tp.PARENT) for p in (*slow, *fast)]
    blocks = range(TOTAL // SIZE)
    jobs = [(str(a), str(b), k) for k in blocks for a, b in pairs]
    won = defaultdict(dict)
    with get_context("spawn").Pool(4, te._init) as workers:
        for a, b, k, points in workers.imap_unordered(play, jobs):
            won[a, b][k] = points
    tg.FIRST = FIRST  # `seats` repeats the draws of these games
    drawn = np.concatenate([tg.seats(k, len(tg.teams())) for k in blocks])[:, 0]
    x = {k: np.concatenate([v[b] for b in blocks]) for k, v in won.items()}

    def rate(keys):
        return tg.interval(np.mean([x[str(a), str(b)] for a, b in keys], 0), drawn)

    out = dict(games=TOTAL, teams=len(tg.teams()))
    out["fast over slow"] = rate(pairs[:4])
    for s, f in zip(SEEDS, fast, strict=True):
        out[f"fast seed {s} over slow"] = rate([(f, b) for b in slow])
    out["slow over V5 C"] = rate([(p, tp.PARENT) for p in slow])
    out["fast over V5 C"] = rate([(p, tp.PARENT) for p in fast])
    data = np.load(te.CACHE)
    source, game, _, result, *_ = data["meta"].T
    who = np.array(
        [
            data["accounts"][int(g)] if k == 0 else str(int(g))
            for k, g in zip(source, game, strict=True)
        ]
    )
    old, new = (np.mean([te.forecasts(p) for p in arm], 0) for arm in (slow, fast))
    each = [np.mean([(te.forecasts(p) - result) ** 2 for p in arm], 0) for arm in (slow, fast)]
    for name, use in (("ranked", source == 0), ("public", source == 1)):
        out[f"forecasts, {name}: averaged models"] = te.compare(
            new[use], old[use], result[use], who[use]
        )
        # Resample opposing accounts; negative means the faster rate forecasts better.
        _, group = np.unique(who[use], return_inverse=True)
        gap = tg.interval((each[1] - each[0])[use], group)
        out[f"forecasts, {name}: Brier change x100, mean of single models"] = gap
    save_json(ROOT / f"score_{games}.json", out)
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train", "score"))
    p.add_argument("--rate", type=float)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--games", type=int, default=100_000)
    p.add_argument("--mode", choices=tuple(big.MODES), default="daytime")
    a = p.parse_args()
    if a.what == "train":
        return train(a.rate, a.seed, a.games, a.mode)
    score(a.games)


if __name__ == "__main__":
    main()
