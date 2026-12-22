"""Did practising with our own team teach general skill, or only our team?

The models from trial_average play held-out ladder teams in BOTH seats, so our ranked team is
never on the board. Each model faces the same teams and engine seeds. Marks, fixed before running:
  general   own-team average beats the general-practice average with its 95% range above zero
  special   its gain here is under half of its 3.6-point gain with our own team
  harm      it loses to V5 C here with its range below zero
Also reports how our team ranks among those teams when V5 C plays every side.
"""

from __future__ import annotations

from collections import defaultdict
import json
from multiprocessing import get_context

import numpy as np

from offline import trial_eval as te
from offline import v5_coverage_pool as pool
from selfplay import trial_practice as tp
from selfplay.v5_teacher import save_json

FIRST = 92_500_000
TOTAL, SIZE = 6000, 100


def members(team):
    return {pool.base_roster((pool.member_species(m),))[0] for m in team.split("]")}


def teams():
    """Held-out ladder teams, without near-copies of ours."""
    ours = members(tp.OWN.read_text().strip())
    rows = json.loads((te.ROOT / "teams.json").read_text())["test"]
    return [r["team"] for r in rows if len(members(r["team"]) & ours) < 5]


def seats(block, count):
    """(learner's team, opponent's team) for each game, repeating the collector's draws."""
    rng, out = np.random.default_rng(FIRST + block), []
    p = np.full(count, 1 / count)
    for i in range(SIZE):
        pair = rng.choice(count, 2, replace=False, p=p)
        rng.integers(1, 65536, 4)
        out.append((pair[i % 2], pair[1 - i % 2]))
    return np.array(out)


def play(job):
    path, foe, block = job
    for p in (path, foe):
        if p not in te._CACHE:
            te._CACHE[p] = tp.load(p, "cpu")[0].requires_grad_(False)
    rows = [(t, 1.0) for t in teams()]
    _, pv = tp.collect(
        te._CACHE[path], rows, None, SIZE, FIRST + block, "cpu", opponent=te._CACHE[foe]
    )
    return path, foe, block, ((pv["target"] + 1) / 2).tolist()


def interval(diff, group, draws=4000):
    sums, counts = np.bincount(group, diff), np.bincount(group)
    pick = np.random.default_rng(9).integers(len(counts), size=(draws, len(counts)))
    lo, hi = np.quantile(sums[pick].sum(1) / counts[pick].sum(1), [0.025, 0.975])
    return [round(100 * float(v), 1) for v in (diff.mean(), lo, hi)]


def main():
    count, folder = len(teams()), te.ROOT / "averaged"
    models = {
        "V5 C": tp.PARENT,
        "own average": folder / "own_all.pt",
        "general average": folder / "normal_all.pt",
        "own 92": te.ROOT / "own_92000000/policy_100000.pt",
        "own 93": te.ROOT / "own_93000000/policy_100000.pt",
    }
    foes, blocks = [str(tp.PARENT), str(te.V4)], range(TOTAL // SIZE)
    jobs = [(str(p), f, b) for b in blocks for f in foes for p in models.values()]
    score = defaultdict(dict)
    with get_context("spawn").Pool(3, te._init) as workers:
        for i, (p, f, b, won) in enumerate(workers.imap_unordered(play, jobs), 1):
            score[p, f][b] = won
            if i % 60 == 0:
                print(i, "of", len(jobs), flush=True)
    drawn = np.concatenate([seats(b, count) for b in blocks])
    by = {
        (n, f): np.concatenate([score[str(p), f][b] for b in blocks])
        for n, p in models.items()
        for f in foes
    }
    mean = {n: np.mean([by[n, f] for f in foes], 0) for n in models}
    out = {"teams": count, "win": {n: round(100 * float(v.mean()), 1) for n, v in mean.items()}}
    for new, old in (
        ("own average", "V5 C"),
        ("own average", "general average"),
        ("general average", "V5 C"),
        ("own 92", "V5 C"),
        ("own 93", "V5 C"),
    ):
        diff = mean[new] - mean[old]
        out[f"{new} over {old}"] = dict(
            by_our_seat_team=interval(diff, drawn[:, 0]), by_foe_team=interval(diff, drawn[:, 1])
        )
    # V5 C on both sides: each team's win rate, and ours against the same teams.
    won = by["V5 C", foes[0]]
    wins = np.bincount(drawn[:, 0], won, count) + np.bincount(drawn[:, 1], 1 - won, count)
    rates = wins / (np.bincount(drawn[:, 0], None, count) + np.bincount(drawn[:, 1], None, count))
    out["team win rates, V5 C on both sides"] = sorted(round(100 * float(r), 1) for r in rates)
    save_json(te.ROOT / "general.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
