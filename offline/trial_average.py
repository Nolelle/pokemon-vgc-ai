"""Do averaged weights play better than the last checkpoint? A test for noisy updates."""

from __future__ import annotations

import json
import sys

import torch

from offline import trial_eval as te
from selfplay.train_v5_campaign import atomic
from selfplay.v5_teacher import save_json

FIRST = 89_500_000


def average(paths, out):
    states = [torch.load(p, map_location="cpu", weights_only=True) for p in paths]
    mean = {
        k: torch.stack([s["model"][k].double() for s in states]).mean(0).to(v.dtype)
        if v.is_floating_point()
        else v
        for k, v in states[0]["model"].items()
    }
    atomic(dict(arm=states[0]["arm"], games=0, source=list(map(str, paths)), model=mean), out)
    return out


def main():
    seeds, foes = sys.argv[1:], [te.tp.PARENT, te.V4]
    out = {}
    folder = te.ROOT / "averaged"
    folder.mkdir(exist_ok=True)
    groups = {}
    for arm in ("own", "normal"):
        last = [te.ROOT / f"{arm}_{s}/policy_100000.pt" for s in seeds]
        within = [
            average(
                [te.ROOT / f"{arm}_{s}/policy_{n}.pt" for n in range(20000, 100001, 10000)],
                folder / f"{arm}_{s}.pt",
            )
            for s in seeds
        ]
        groups[arm] = last, within, [average(within, folder / f"{arm}_all.pt")]
    paths = [p for g in groups.values() for part in g for p in part]
    score = te.games(paths, foes, 6000, 100, FIRST)
    for arm, (last, within, both) in groups.items():
        for name, new, old in (
            ("averaged over last", within, last),
            ("averaged across seeds over last", both, last),
            ("averaged over parent", within, [te.tp.PARENT]),
            ("averaged across seeds over parent", both, [te.tp.PARENT]),
            ("last over parent", last, [te.tp.PARENT]),
        ):
            out[f"{arm}: {name}"] = te.contrast(score, new, old, foes, 100, FIRST)
    save_json(te.ROOT / "average.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
