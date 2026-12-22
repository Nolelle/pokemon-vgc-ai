"""Does practising against a trained rival help? Spar against stay, the same start and seeds.

Marks, fixed before training finished. Both are needed:
  1. spar beats stay by 2+ points against V5 C and V4, 95% range above zero, both seeds positive
  2. spar beats stay by 2+ points against rival 95000000, which no model trained against
"""

from __future__ import annotations

import json
import sys

from offline import trial_eval as te
from selfplay.v5_teacher import save_json

FIRST = 90_500_000


def main():
    seeds = sys.argv[1:]
    usual, unseen = [te.tp.PARENT, te.V4], te.ROOT / "rival_95000000/policy_40000.pt"
    start = te.ROOT / "own_92000000/policy_100000.pt"
    spar, stay = (
        [te.ROOT / f"{a}_{s}" / "policy_40000.pt" for s in seeds] for a in ("spar", "stay")
    )
    score = te.games([start, *spar, *stay, te.tp.PARENT], [*usual, unseen], 6000, 100, FIRST)
    rows = {
        "spar over stay, usual opponents": (spar, stay, usual),
        "spar over stay, unseen rival": (spar, stay, [unseen]),
        "spar over V5 C, usual opponents": (spar, [te.tp.PARENT], usual),
        "stay over V5 C, usual opponents": (stay, [te.tp.PARENT], usual),
        "stay over start, usual opponents": (stay, [start], usual),
    }
    for s, a, b in zip(seeds, spar, stay, strict=True):
        rows[f"spar over stay, usual opponents, seed {s}"] = [a], [b], usual
    out = {k: te.contrast(score, a, b, foes, 100, FIRST) for k, (a, b, foes) in rows.items()}
    save_json(te.ROOT / "spar.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
