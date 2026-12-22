"""Check 2: does the human-like model still play well enough to practise against?

It meets V5 C on held-out ladder teams in both seats and samples its choices. The mark, fixed
before training, is 40% wins with the top rating tag. Habits are compared with V5 C in the same
games. Run: python -m offline.human_play NAME [GAMES]
"""

from __future__ import annotations

from collections import defaultdict
import json
from multiprocessing import get_context
import os
import sys

import numpy as np
import torch

from offline import human_model as hm
from offline import trial_general as tg
from offline.human_accounts import OUT
from offline.human_labels import MOVES
from selfplay import trial_practice as tp
from selfplay.v5_teacher import save_json
from vgc.rl.rust_policy import _PROTECT_MOVES

FIRST, SIZE = 96_000_000, 100
GUARD = np.array([m in _PROTECT_MOVES for m in MOVES])
_CACHE = {}


def _init():
    os.nice(5)
    torch.set_num_threads(1)


def habits(r):
    """Counts of paired choices on ordinary turns with two Pokemon able to act."""
    obs, act = r["obs"].numpy(), r["actions"].numpy()
    mons = obs[:, : 6 * 95].reshape(-1, 6, 95)
    swap = (act >= 40) & (act < 46)
    guard = np.zeros_like(swap)
    for s in range(2):
        row = (mons[:, :, 3] == s + 1).argmax(1)
        move = act[:, s] < 40
        ids = mons[np.arange(len(act)), row][:, 4:8].astype(int)
        guard[:, s] = move & GUARD[ids[np.arange(len(act)), np.minimum(act[:, s] // 10, 3)]]
    # Replacements after a knock-out offer no moves.
    turn = r["masks"].numpy()[:, :, :40].any(2)
    both = turn.all(1)
    return dict(
        slots=int(turn.sum()),
        switches=int((swap & turn).sum()),
        protects=int((guard & turn).sum()),
        pairs=int(both.sum()),
        double_switch=int(swap[both].all(1).sum()),
        double_protect=int(guard[both].all(1).sum()),
        turns=int(turn.any(1).sum()),
    )


def cool(model, heat):
    """Divide the move and preview scores by heat before sampling (exploration only)."""
    for part in ("slot0_logits", "slot1_logits", "preview_logits"):
        real = getattr(type(model), part)
        setattr(model, part, lambda *a, real=real: real(model, *a) / heat)


def play(job):
    name, band, heat, block = job
    if name not in _CACHE:
        _CACHE[name] = hm.load(name)
        _CACHE.setdefault("v5", hm.load("v5"))
    model = _CACHE[name]
    model.band = band
    cool(model, heat)
    rows = [(t, 1.0) for t in tg.teams()]
    r, pv = tp.collect(model, rows, None, SIZE, FIRST + block, "cpu", opponent=_CACHE["v5"])
    return name, band, heat, block, ((pv["target"] + 1) / 2).tolist(), habits(r)


def seats(block, count):
    rng, out = np.random.default_rng(FIRST + block), []
    p = np.full(count, 1 / count)
    for i in range(SIZE):
        pair = rng.choice(count, 2, replace=False, p=p)
        rng.integers(1, 65536, 4)
        out.append((pair[i % 2], pair[1 - i % 2]))
    return np.array(out)


def main():
    name, total = sys.argv[1], int(sys.argv[2]) if len(sys.argv) > 2 else 6000
    arms = [(name, b, 1.0) for b in range(4)] + [("v5", 0, 1.0)]
    arms += [(name, 3, 0.5), (name, 3, 0.1)]  # explains a failure; never part of the mark
    jobs = [(*a, b) for b in range(total // SIZE) for a in arms]
    won, seen = defaultdict(dict), defaultdict(lambda: defaultdict(int))
    with get_context("spawn").Pool(4, _init) as workers:
        for n, band, heat, block, points, h in workers.imap_unordered(play, jobs):
            won[n, band, heat][block] = points
            for k, v in h.items():
                seen[n, band, heat][k] += v
    count = len(tg.teams())
    drawn = np.concatenate([seats(b, count) for b in range(total // SIZE)])
    out = {"teams": count, "games per arm": total}
    for n, band, heat in arms:
        x = np.concatenate([won[n, band, heat][b] for b in range(total // SIZE)])
        h = seen[n, band, heat]
        label = "V5 C against itself" if n == "v5" else f"rating band {band}"
        label += "" if heat == 1 else f", scores divided by {heat}"
        out[label] = dict(
            win=tg.interval(x, drawn[:, 0]),
            switches=round(100 * h["switches"] / h["slots"], 1),
            protects=round(100 * h["protects"] / h["slots"], 1),
            double_switch=round(100 * h["double_switch"] / h["pairs"], 1),
            double_protect=round(100 * h["double_protect"] / h["pairs"], 1),
            turns_per_game=round(h["turns"] / total, 1),
        )
    save_json(OUT / f"play_{name}.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
