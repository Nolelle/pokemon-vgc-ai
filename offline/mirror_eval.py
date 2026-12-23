"""Head-to-head scores in which both models play both sides of every matchup.

Games come in pairs with the same two teams in the same seats and the models swapped, so an easy
or hard draw of teams cancels. Teams are the 59 held-out ladder teams that no model trained on.
"""

from __future__ import annotations

from collections import defaultdict
from multiprocessing import get_context

import numpy as np
import pikapro

from offline import trial_eval as te
from offline import trial_general as tg
from selfplay import trial_practice as tp
from selfplay import v5_league_rollout

SIZE = 100
_MODELS = {}


class Mirror:
    """Stands in for pikapro.Battle: every odd game reuses the previous game's teams."""

    def __init__(self, names):
        self.names, self.seen, self.pair = names, [], None

    def __call__(self, format_id, teams, **kwargs):
        if len(self.seen) % 2 == 0:
            self.pair = list(teams)
        self.seen.append((self.names[self.pair[0]], self.names[self.pair[1]]))
        return pikapro.Battle(format_id, self.pair, **kwargs)


def _model(path):
    if path not in _MODELS:
        if path.startswith("human"):
            from offline import human_model as hm

            _MODELS[path] = hm.load(path)
            _MODELS[path].band = 3  # the top rating tag, as in its own strength check
        else:
            _MODELS[path] = tp.load(path, "cpu")[0].requires_grad_(False)
    return _MODELS[path]


def _play(job):
    a, b, first, block = job
    teams = tg.teams()
    mirror = Mirror({t: i for i, t in enumerate(teams)})
    saved, v5_league_rollout.pikapro = v5_league_rollout.pikapro, tp.shim(mirror)
    try:
        _, pv = v5_league_rollout.collect(
            _model(a), [(t, 1.0) for t in teams], SIZE, first + block, "cpu", opponent=_model(b)
        )
    finally:
        v5_league_rollout.pikapro = saved
    # The learner sits in seat (game % 2), so a pair of games swaps the models.
    points = ((pv["target"].numpy() + 1) / 2).reshape(-1, 2).mean(1)
    return a, b, block, points, np.array(mirror.seen[::2])


def matches(pairs, games, first, workers=4):
    """Score each (a, b): a's points per mirrored pair, and the two teams of each pair."""
    if games % SIZE:
        raise ValueError(f"Games must be a multiple of {SIZE}")
    blocks = range(games // SIZE)
    jobs = [(str(a), str(b), first, k) for k in blocks for a, b in pairs]
    won, drawn = defaultdict(dict), {}
    with get_context("spawn").Pool(workers, te._init) as pool:
        for a, b, k, points, teams in pool.imap_unordered(_play, jobs):
            won[a, b][k] = points
            if k in drawn and (drawn[k] != teams).any():
                raise ValueError("Matches were not played with the same teams")
            drawn[k] = teams
    return (
        {key: np.concatenate([v[k] for k in blocks]) for key, v in won.items()},
        np.concatenate([drawn[k] for k in blocks]),
    )


def interval(points, teams, draws=4000):
    """Mean with a 95% range that resamples whole teams on both sides of the board."""
    count = teams.max() + 1
    pick = np.random.default_rng(9).multinomial(count, np.full(count, 1 / count), size=draws)
    weight = pick[:, teams[:, 0]] * pick[:, teams[:, 1]]
    means = weight @ points / weight.sum(1)
    lo, hi = np.quantile(means, [0.025, 0.975])
    return [round(100 * float(v), 2) for v in (points.mean(), lo, hi)]


def spread(paths, games, first):
    """How far apart are models from the same recipe and different seeds? Round robin."""
    paths = [str(p) for p in paths]
    pairs = [(a, b) for i, a in enumerate(paths) for b in paths[i + 1 :]]
    won, teams = matches(pairs, games, first)
    # Each model has a strength; a score is the difference between two of them.
    design = np.array([[(p == a) - (p == b) for p in paths] for a, b in pairs], float)
    score = np.array([won[k].mean() - 0.5 for k in pairs])
    strength = np.linalg.lstsq(design, score, rcond=None)[0]
    noise = np.mean([won[k].var(ddof=1) / len(won[k]) for k in pairs])
    seen = strength.var(ddof=1)
    # In a round robin of n, game luck adds noise / n to the variance of fitted strengths.
    true = max(seen - noise / len(paths), 0.0)
    return dict(
        scores={f"{a} | {b}": interval(won[a, b], teams) for a, b in pairs},
        strength=[round(100 * float(s), 2) for s in strength],
        seed_sd=round(100 * float(np.sqrt(true)), 2),
        seed_sd_uncorrected=round(100 * float(np.sqrt(seen)), 2),
    )
