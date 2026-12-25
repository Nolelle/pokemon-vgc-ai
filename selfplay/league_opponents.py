"""Load every kind of frozen practice or test opponent, and choose whom to practise against."""

from __future__ import annotations

from collections import OrderedDict

import numpy as np
import torch
from torch import nn

from selfplay.fast_policy import speed_up
from selfplay.train_v5_extended import make
from vgc.rl.rust_policy import load_rust_policy

HALF_LIFE = 2000  # games against one opponent after which an old result counts half
FLOOR = 0.1  # share of league games spread evenly, so no opponent is ever dropped


def _people(model):
    """Add the rating tag of the models taught from people's games, set to the top band."""
    base = model.base
    base.band_emb = nn.Embedding(4, base.width)
    base.global_proj.register_forward_hook(lambda m, a, out: out + base.band_emb.weight[3])
    return model


def _quick(model):
    """The faster equivalent of a frozen opponent, with its tables worked out once."""
    model = model.eval().requires_grad_(False)
    if getattr(model, "arm", "v5") != "v5":  # the control arm that ignores history
        speed_up(model.base).freeze_tables()
        return model
    speed_up(model).freeze_tables()
    return model


def load(path, *, lean=True):
    """A frozen CPU policy from any checkpoint kind used here."""
    # Mapped weights are shared by every worker process instead of copied into each.
    state = torch.load(path, map_location="cpu", weights_only=True, mmap=True)
    if "rust_policy_version" in state:
        model = load_rust_policy(path)
        return _quick(model) if lean else model.eval().requires_grad_(False)
    arm = state.get("arm")
    model = make(arm if arm in ("A", "B", "C", "D") else "C", "cpu", 12600000)
    if "base.band_emb.weight" in state["model"]:
        model = _people(model)
    model.load_state_dict(state["model"], assign=True)
    return _quick(model) if lean else model.eval().requires_grad_(False)


class Shelf:
    """Keep the most recently used opponents in memory; the league never has more than 24."""

    def __init__(self, size=24):
        self.size, self.models = size, OrderedDict()

    def get(self, path):
        if path not in self.models:
            self.models[path] = load(path)
            if len(self.models) > self.size:
                self.models.popitem(last=False)
        self.models.move_to_end(path)
        return self.models[path]


class Results:
    """The learner's recent score against each opponent, with a slow memory."""

    def __init__(self):
        self.games, self.points = {}, {}

    def add(self, name, games, points):
        keep = 0.5 ** (games / HALF_LIFE)
        self.games[name] = self.games.get(name, 0.0) * keep + games
        self.points[name] = self.points.get(name, 0.0) * keep + points

    def score(self, name):
        """Shrunk towards one half, so a new opponent is tried before it is judged."""
        return (self.points.get(name, 0.0) + 20) / (self.games.get(name, 0.0) + 40)

    def shares(self, names):
        """More practice against opponents that beat the learner (prioritized self-play)."""
        w = np.array([(1 - self.score(n)) ** 2 for n in names])
        return FLOOR / len(names) + (1 - FLOOR) * w / w.sum()
