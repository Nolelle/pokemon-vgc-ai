"""Does turn-by-turn grading (lambda below 1) teach V5 C better? Marks: docs/turn_credit.md.

python -m offline.trial_credit train --lam 1 --seed 101000000 [--games 100000]
"""

from __future__ import annotations

import argparse
from pathlib import Path

import torch

from selfplay import train_v5_big as big
from selfplay.train_v5_campaign import readiness
from selfplay.turn_credit import advantages

ROOT = Path("runs/turn_credit")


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


def main():
    p = argparse.ArgumentParser()
    p.add_argument("what", choices=("train",))
    p.add_argument("--lam", type=float, required=True)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--games", type=int, default=100_000)
    p.add_argument("--mode", choices=tuple(big.MODES), default="daytime")
    a = p.parse_args()
    train(a.lam, a.seed, a.games, a.mode)


if __name__ == "__main__":
    main()
