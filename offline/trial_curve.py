"""Does the own-team gain keep growing? Scores saved checkpoints on the confirmation games."""

from __future__ import annotations

import json
import sys

from offline import trial_eval as te
from selfplay.v5_teacher import save_json


def main():
    seeds, steps, foes = sys.argv[1:], (20000, 40000, 60000, 80000, 100000), [te.tp.PARENT, te.V4]
    path = {
        (arm, s, n): te.ROOT / f"{arm}_{s}" / f"policy_{n}.pt"
        for arm in ("own", "normal")
        for s in seeds
        for n in steps
    }
    score = te.games(list(path.values()), foes, 4000, 100, te.CONFIRM)
    out = {}
    for n in steps:
        own, normal = ([path[a, s, n] for s in seeds] for a in ("own", "normal"))
        for name, new, old in (
            ("own over normal", own, normal),
            ("own over parent", own, [te.tp.PARENT]),
        ):
            out[f"{n} {name}"] = te.contrast(score, new, old, foes, 100, te.CONFIRM)
    last = [path["own", s, steps[-1]] for s in seeds]
    first = [path["own", s, steps[0]] for s in seeds]
    out["own, 100000 over 20000"] = te.contrast(score, last, first, foes, 100, te.CONFIRM)
    save_json(te.ROOT / "curve.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
