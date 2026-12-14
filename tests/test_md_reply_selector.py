from itertools import combinations
from types import SimpleNamespace

import numpy as np
import pytest

from offline import md_reply_selector as selector


def test_exact_move_coverage_retains_the_two_strongest_joint_choices():
    ranked = (
        "move 1 1, move 1 1",
        "move 1 2 mega, move 1 2",
        "move 2 1, move 2 1",
        "move 2 1, move 3 1",
        "move 3 1, move 2 1",
        "move 3 2, move 2 2",
    )
    assert selector.select_move_coverage(ranked, 4) == (0, 1, 3, 4)
    assert selector.select_move_coverage(ranked, 5) == (0, 1, 2, 3, 4)
    assert selector.select_move_coverage(ranked, 1) == (0,)


def test_selection_matches_exhaustive_coverage_and_prior_order():
    rng = np.random.default_rng(20261211)
    alphabet = ("pass", "switch 3", "move 1 1", "move 1 2", "move 2 1", "move 3")
    all_choices = [(a, b) for a in alphabet for b in alphabet]
    for _ in range(30):
        ranked = [all_choices[i] for i in rng.choice(len(all_choices), 12, replace=False)]

        def score(indices):
            covered = {
                (slot, action.split()[1])
                for idx in indices
                for slot, action in enumerate(ranked[idx])
                if action.startswith("move ")
            }
            return -len(covered), indices

        choices = [", ".join(pair) for pair in ranked]
        budget = 5
        expected = min(
            ((0, 1, *combo) for combo in combinations(range(2, len(choices)), budget - 2)),
            key=score,
        )
        assert selector.select_move_coverage(choices, budget) == expected


def test_patch_only_changes_the_tagged_opponent_root_and_restores_methods(monkeypatch):
    class Battle:
        kind = "move"

        def request_kind(self, side):
            return self.kind

        def legal_choices(self, side):
            assert side == 0
            return tuple(wires.values())[1:]

    class Root:
        def __init__(self):
            self.battle = Battle()
            self.our_side_idx = 1
            self.opp_side_idx = 0

        def encode_obs(self, battle, side):
            return np.array([side])

    class Mirror:
        def build(self):
            return Root()

    class Policy:
        def top_joint_actions(self, obs, mask, min_switches, space, *, limit):
            calls.append(limit)
            return list(wires), probabilities, 0.25

    wires = {
        (1, 1): "move 1, switch 3",
        (1, 2): "move 1 1, move 1 1",
        (2, 2): "move 1 2 mega, move 1 1",
        (1, 3): "move 1 1, move 1 2",
        (3, 4): "move 2, move 2",
    }
    probabilities = np.array([0.45, 0.25, 0.20, 0.09, 0.01])
    calls = []
    monkeypatch.setattr(selector.search, "_switch_row_maps", lambda *_: ({}, {}))
    monkeypatch.setattr(selector.search, "_choice_str_from_slots", lambda a, b, *_: wires[a, b])
    policy, mirror = Policy(), Mirror()
    original_rank, original_build = policy.top_joint_actions, mirror.build
    mask = np.ones(12, dtype=bool)
    space = SimpleNamespace(slot_size=6)

    with pytest.raises(RuntimeError, match="matches matrix search"):
        with selector.patch_opponent_reply_selector(policy, mirror, actions=3):
            root = mirror.build()
            own = root.encode_obs(root.battle, 1)
            assert policy.top_joint_actions(own, mask, 0, space, limit=24)[0] == list(wires)
            clone_obs = root.encode_obs(Battle(), 0)
            assert policy.top_joint_actions(clone_obs, mask, 0, space, limit=24)[0] == list(wires)
            root.battle.kind = "force_switch"
            forced = root.encode_obs(root.battle, 0)
            assert policy.top_joint_actions(forced, mask, 0, space, limit=24)[0] == list(wires)
            root.battle.kind = "move"
            opp = root.encode_obs(root.battle, 0)
            chosen, priors, value = policy.top_joint_actions(opp, mask, 0, space, limit=24)
            assert chosen == [(1, 2), (2, 2), (3, 4)]
            assert list(priors) == [0.25, 0.20, 0.01]
            assert value == 0.25
            assert policy.top_joint_actions(opp, mask, 0, space, limit=24)[0] == list(wires)
            mismatched = root.encode_obs(root.battle, 0)
            policy.top_joint_actions(mismatched, mask, 0, space, limit=23)

    assert calls == [24, 24, 24, 36, 24]
    assert policy.top_joint_actions == original_rank
    assert mirror.build == original_build
    assert "encode_obs" not in vars(root)
