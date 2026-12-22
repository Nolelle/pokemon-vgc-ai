"""Two checks on noisy updates.

average SEED...  Does averaging separate runs help again, on the "stay" runs? Mark: the average
                 beats the last checkpoints by 1+ point with its 95% range above zero.
batch SEED...    "steady" against "own", same seeds and games. Mark: 2+ points, 95% range above
                 zero, both seeds positive.
"""

from __future__ import annotations

import json
import sys

from offline import trial_eval as te
from offline.trial_average import average
from selfplay.v5_teacher import save_json

FIRST = 91_500_000


def main():
    mode, seeds = sys.argv[1], sys.argv[2:]
    foes, parent = [te.tp.PARENT, te.V4], [te.tp.PARENT]
    folder = te.ROOT / "averaged"

    def saved(arm, *games):
        return [[te.ROOT / f"{arm}_{s}" / f"policy_{n}.pt" for n in games] for s in seeds]

    def mean(arm, *games):
        paths = [p for run in saved(arm, *games) for p in run]
        return [average(paths, folder / f"{arm}_{'_'.join(seeds)}.pt")]

    if mode == "average":
        last = [run[-1] for run in saved("stay", 40000)]
        both = mean("stay", 10000, 20000, 30000, 40000)
        rows = {
            "average over last": (both, last),
            "average over V5 C": (both, parent),
            "last over V5 C": (last, parent),
        }
    else:
        steady, own = ([run[0] for run in saved(a, 100000)] for a in ("steady", "own"))
        late = range(60000, 100001, 10000)
        a, b = mean("steady", *late), mean("own", *late)
        rows = {
            "steady over own": (steady, own),
            "steady over V5 C": (steady, parent),
            "averaged steady over averaged own": (a, b),
            "averaged steady over V5 C": (a, parent),
            "averaged own over V5 C": (b, parent),
        }
        for s, x, y in zip(seeds, steady, own, strict=True):
            rows[f"steady over own, seed {s}"] = [x], [y]
    paths = list(dict.fromkeys(p for pair in rows.values() for side in pair for p in side))
    score = te.games(paths, foes, 6000, 100, FIRST)
    out = {k: te.contrast(score, a, b, foes, 100, FIRST) for k, (a, b) in rows.items()}
    save_json(te.ROOT / f"steady_{mode}.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
