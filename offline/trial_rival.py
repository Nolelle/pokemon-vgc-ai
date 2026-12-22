"""Does a rival trained only to beat our team find the weaknesses real opponents found?

Our frozen own-team model plays every held-out ladder team against (a) V5 C, the usual practice
opponent, and (b) each rival. Per-team win rates are compared with the real ranked results.
"""

from __future__ import annotations

from collections import defaultdict
import json
import sys

import numpy as np

from offline import diag_rosters as dr
from offline import trial_eval as te
from selfplay.v5_teacher import save_json


def ranks(x):
    _, inverse, counts = np.unique(x, return_inverse=True, return_counts=True)
    return (np.cumsum(counts) - (counts - 1) / 2)[inverse]


def main():
    rivals = [te.ROOT / f"rival_{s}" / "policy_40000.pt" for s in sys.argv[1:]]
    ours, foes = te.ROOT / "own_92000000/policy_100000.pt", [te.tp.PARENT, *rivals]
    score = te.games([ours], foes, 9000, 100, te.CONFIRM + 1_000_000)
    teams = json.loads((te.ROOT / "teams.json").read_text())["test"]
    real = defaultdict(list)
    for g in dr.load_games():
        if g["v5"]:
            real[g["forms"]].append(g["won"])
    counts = np.array([len(real[tuple(t["forms"])]) for t in teams], float)
    won = np.array([np.sum(real[tuple(t["forms"])]) for t in teams], float)
    use = counts >= 3
    met = np.concatenate([te.opponents(b, 100, te.CONFIRM + 1_000_000) for b in range(90)])
    rng = np.random.default_rng(12)
    picks = rng.integers(int(use.sum()), size=(4000, int(use.sum())))
    per, out = {}, {}

    def match(rate, i):
        return np.corrcoef(ranks(rate[use][i]), ranks((won / counts)[use][i]))[0, 1]

    for f in map(str, foes):
        points = np.concatenate([score[str(ours), f][b] for b in range(90)])
        per[f] = np.bincount(met, points, len(teams)) / np.bincount(met, minlength=len(teams))
        every = np.arange(int(use.sum()))
        boot = [match(per[f], i) for i in picks]
        out[f] = dict(
            our_win=round(float(points.mean()), 3),
            level_on_met_teams=round(float(np.average(per[f][use], weights=counts[use])), 3),
            real_on_met_teams=round(float(won[use].sum() / counts[use].sum()), 3),
            teams=int(use.sum()),
            rank_match=[
                round(float(v), 3)
                for v in (match(per[f], every), *np.nanquantile(boot, [0.025, 0.975]))
            ],
        )
        if f != str(te.tp.PARENT):
            base = per[str(te.tp.PARENT)]
            drop = base - per[f]
            b = drop[rng.integers(len(teams), size=(4000, len(teams)))].mean(1)
            gain = [match(per[f], i) - match(base, i) for i in picks]
            out[f]["win_rate_drop"] = [
                round(float(v), 3) for v in (drop.mean(), *np.quantile(b, [0.025, 0.975]))
            ]
            out[f]["rank_match_gain"] = [
                round(float(v), 3)
                for v in (
                    match(per[f], every) - match(base, every),
                    *np.nanquantile(gain, [0.025, 0.975]),
                )
            ]
    save_json(te.ROOT / "rival.json", out)
    for k, v in out.items():
        print(k, json.dumps(v))


if __name__ == "__main__":
    main()
