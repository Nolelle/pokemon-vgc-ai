"""Practice teams that change from game to game, so no exact team or set can be memorised.

Teams come from two sources: the original practice pool and lineups met in public ladder games.
In half of the drawn teams each Pokemon may be given another complete set that the same species
carries elsewhere in those sources (item, ability, moves, nature and Stat Points together, so every
set stays coherent). Item Clause and each Pokemon's Mega Stone status are kept.
"""

from __future__ import annotations

from collections import defaultdict
import json
from pathlib import Path

import numpy as np
import pikapro

from selfplay.train_v5_campaign import roster

LADDER = Path("runs/trial_practice/teams.json")
HELD_OUT = Path("data/selfplay/md_evaluation_20261211")
LADDER_SHARE, CHANGED, SWAP = 0.4, 0.5, 1 / 3


def _id(text):
    return "".join(c for c in text.lower() if c.isalnum())


def _parts(member):
    f = member.split("|")
    return _id(f[1] or f[0]), _id(f[2])


def mega_stones():
    species = json.loads(Path("data/champions/species.json").read_text())
    return {_id(s["requiredItem"]) for s in species.values() if s.get("requiredItem")}


def held_out():
    """Rosters of every team kept for testing."""
    teams = [r["team"] for r in json.loads(LADDER.read_text())["test"]]
    for name in ("expanded", "final"):
        rows = json.loads((HELD_OUT / f"{name}_manifest.json").read_text())
        teams += [(HELD_OUT / r["file"]).read_text().strip() for r in rows]
    return {roster(t) for t in teams}


def sources(pool):
    """(team, weight) rows from both sources, without any test roster."""
    ladder = [(r["team"], r["games"] ** 0.5) for r in json.loads(LADDER.read_text())["train"]]
    closed, rows = held_out(), []
    for share, part in ((1 - LADDER_SHARE, pool), (LADDER_SHARE, ladder)):
        kept = [(t, w) for t, w in part if roster(t) not in closed]
        total = sum(w for _, w in kept)
        rows += [(t, share * w / total) for t, w in kept]
    return rows


class VariedTeams:
    """Stands in for pikapro.Battle: replaces the drawn pair with two varied teams."""

    def __init__(self, rows, seed=0):
        self.teams = [t.split("]") for t, _ in rows]
        p = np.array([w for _, w in rows], float)
        self.p = np.cumsum(p / p.sum())
        self.stones = mega_stones()
        sets = defaultdict(lambda: defaultdict(float))
        for team, (_, w) in zip(self.teams, rows, strict=True):
            for m in team:
                sets[self._key(m)][m] += w
        # Square root: common sets stay common, but rare ones are met too.
        self.sets = {}
        for k, found in sets.items():
            q = np.sqrt(list(found.values()))
            self.sets[k] = list(found), np.cumsum(q / q.sum())
        self.reseed(seed)

    def reseed(self, seed):
        self.rng = np.random.default_rng(seed)
        return self

    def _key(self, member):
        species, item = _parts(member)
        return species, item in self.stones

    def _pick(self, options, cumulative):
        at = np.searchsorted(cumulative, self.rng.random(), side="right")
        return options[min(at, len(options) - 1)]

    def draw(self):
        team = self._pick(self.teams, self.p)
        if self.rng.random() >= CHANGED:
            return "]".join(team)
        team = list(team)
        for i, member in enumerate(team):
            if self.rng.random() < SWAP:
                new = self._pick(*self.sets[self._key(member)])
                item = _parts(new)[1]
                if not item or item not in {_parts(m)[1] for j, m in enumerate(team) if j != i}:
                    team[i] = new
        return "]".join(team)

    def __call__(self, format_id, teams, **kwargs):
        return pikapro.Battle(format_id, [self.draw(), self.draw()], **kwargs)
