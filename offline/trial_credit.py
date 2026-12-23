"""Does turn-by-turn grading (lambda below 1) teach V5 C better? Marks: docs/turn_credit.md.

python -m offline.trial_credit train --lam 0.6 --seed 97000000 [--games 100000]
python -m offline.trial_credit score
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from offline import mirror_eval as me
from offline import trial_rate
from selfplay import trial_practice as tp
from selfplay import train_v5_big as big
from selfplay.train_v5_campaign import readiness
from selfplay.turn_credit import advantages
from selfplay.v5_teacher import save_json

ROOT = Path("runs/turn_credit")
LAM, SEEDS = 0.6, (97_000_000, 98_000_000, 101_000_000, 102_000_000)
FIRST, HUMAN = 99_700_000, "human_v2"
SEED_SD = 0.7  # points between seeds of one recipe, measured before the trial


def folder(lam):
    return ROOT / f"lambda_{lam:g}"


def graded(rows, lam):
    """Turn-by-turn advantages, rescaled to the usual spread.

    Without this a smaller lambda would also shrink the policy's share of the loss against the
    value and entropy terms, which is a different experiment.
    """
    usual, new = advantages(rows, 1.0), advantages(rows, lam)
    return new * (usual.std() / new.std()), float(usual.std()), float(new.std())


def train(lam, seed, games, mode):
    readiness()
    torch.set_num_threads(1)
    update = big.update

    def turned(model, opt, collector, rows, *args, **kwargs):
        adv, usual, new = graded(rows, lam)
        out = update(model, opt, collector, dict(rows, advantage=adv), *args, **kwargs)
        return dict(out, lam=lam, usual_sd=usual, new_sd=new)

    big.update = turned
    history = big.train("configs/v5_big.json", "normal", seed, games, mode, root=folder(lam))
    if any(h["lam"] != lam for h in history):
        raise ValueError("Some batches used another lambda")


def score(each, games):
    new = [str(folder(LAM) / f"normal_{s}" / f"policy_{games}.pt") for s in SEEDS]
    old = [
        str(trial_rate.folder("1e-05") / f"normal_{s}" / f"policy_{games}.pt")
        for s in trial_rate.SEEDS
    ]
    pairs = [(a, b) for a in new for b in old]
    pairs += [(a, b) for a in (*new, *old) for b in (str(tp.PARENT), HUMAN)]
    won, teams = me.matches(pairs, each, FIRST)

    def result(points, by_new, by_old):
        """Mean and range: resampled teams plus the spread between seeds of both arms."""
        mean, lo, hi = me.interval(points, teams)
        gaps = [100 * float(np.var(x, ddof=1)) ** 0.5 for x in (by_new, by_old) if len(x) > 1]
        sd = max(SEED_SD, *gaps)
        seeds = sum(1 / len(x) for x in (by_new, by_old) if len(x))
        se = (((hi - lo) / 3.92) ** 2 + sd**2 * seeds) ** 0.5
        return dict(
            range=[round(mean + k * se, 2) for k in (0, -1.96, 1.96)], teams=[lo, hi], seed_sd=sd
        )

    def by(models, foe):
        return [float(won[m, foe].mean()) for m in models]

    seeds = [float(np.mean([won[a, b].mean() for b in old])) for a in new]
    against = [float(np.mean([won[a, b].mean() for a in new])) for b in old]
    out = dict(games_per_pairing=each, by_new_seed=[round(100 * x, 2) for x in seeds])
    out["new against controls"] = result(np.mean([won[k] for k in pairs[:8]], 0), seeds, against)
    for name, foe in (("V5 C", str(tp.PARENT)), (HUMAN, HUMAN)):
        a, b = (np.mean([won[m, foe] for m in arm], 0) for arm in (new, old))
        out[f"new against {name}"] = result(a, by(new, foe), [])
        out[f"controls against {name}"] = result(b, by(old, foe), [])
        out[f"difference against {name}"] = result(a - b, by(new, foe), by(old, foe))
    save_json(ROOT / f"score_{games}.json", out)
    print(json.dumps(out, indent=1))


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train", "score"))
    p.add_argument("--lam", type=float, default=LAM)
    p.add_argument("--seed", type=int, choices=SEEDS)
    p.add_argument("--games", type=int, default=100_000)
    p.add_argument("--mode", choices=tuple(big.MODES), default="daytime")
    p.add_argument("--each", type=int, default=10_000, help="scoring games per pairing")
    a = p.parse_args()
    if a.what == "score":
        return score(a.each, a.games)
    train(a.lam, a.seed, a.games, a.mode)


if __name__ == "__main__":
    main()
