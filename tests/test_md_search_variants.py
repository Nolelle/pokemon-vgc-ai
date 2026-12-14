from types import SimpleNamespace

import numpy as np

from offline import md_search_variants as variants


def test_a1_ranks_summed_plan_mass_and_retains_exact_representatives():
    wires = [
        "move 2 1, switch 3",
        "move 1 1, switch 3",
        "move 1 2, switch 3",
        "move 1 1 mega, switch 3",
        "move 1 1, switch 4",
    ]
    probs = [0.33, 0.24, 0.22, 0.14, 0.07]
    assert variants.choose_replies(wires, probs, 3, "a1") == [1, 0, 3]
    assert variants.choose_replies(wires, probs, 5, "a1") == [1, 0, 3, 4, 2]


def test_a2_rewards_joint_and_slot_coverage_including_switches():
    wires = [
        "move 1 1, move 1",
        "move 1 2, move 1",
        "move 1 1, move 2",
        "switch 3, move 1",
        "switch 3, move 2",
    ]
    probs = [0.34, 0.26, 0.16, 0.15, 0.09]
    assert variants.choose_replies(wires, probs, 3, "a2") == [0, 2, 3]
    assert variants.choose_replies(wires, probs, 4, "a2") == [0, 2, 3, 1]


def test_a3_keeps_two_likely_wires_and_uses_bounded_threat_screen():
    wires = ["move 1 1, move 1", "move 1 2, move 1"] + [
        f"move {i}, switch {j}" for i in (2, 3, 4) for j in (3, 4, 5)
    ]
    probs = np.arange(len(wires), 0, -1, dtype=float)

    def threats(screened):
        assert screened == wires[2:8]
        return [1.0, 1.0, 1.0, -1.0, 1.0, 1.0]

    assert variants.choose_replies(wires, probs, 3, "a3", threats) == [0, 1, 5]


def test_a3_uses_only_tagged_opponent_root_and_existing_own_ranking(monkeypatch):
    pairs = [(i, i) for i in range(1, 6)]
    wires = [f"move {i}, pass" for i in range(1, 6)]
    probabilities = np.array([0.42, 0.26, 0.17, 0.10, 0.05])
    calls = []

    class Battle:
        def __init__(self, index):
            self.index = index

        def request_kind(self, side):
            return "move"

        def legal_choices(self, side):
            return wires[1:] if side == 0 and self.index == 1 else wires

    class Root:
        our_side_idx = 0
        opp_side_idx = 1

        def __init__(self, index):
            self.battle = Battle(index)

        def encode_obs(self, battle, side):
            return np.array([side])

    class Mirror:
        def build(self, index):
            return Root(index)

    class Policy:
        def top_joint_actions(self, obs, mask, min_switches, space, *, limit):
            calls.append(limit)
            return pairs, probabilities, 0.25

    policy, mirror = Policy(), Mirror()
    original_rank, original_build = policy.top_joint_actions, mirror.build
    mask = np.ones(12, dtype=bool)
    space = SimpleNamespace(slot_size=6)
    monkeypatch.setattr(variants.search, "_switch_row_maps", lambda *_: ({}, {}))
    monkeypatch.setattr(variants.search, "_choice_str_from_slots", lambda a, *_: wires[a - 1])

    def threat_values(root, own_wire, replies, observed_policy, observed_space, seed):
        assert root is first and own_wire == wires[1] and wires[0] not in replies
        assert observed_policy is policy and observed_space is space and len(seed) == 4
        return [1.0, -1.0, 1.0]

    monkeypatch.setattr(variants, "_one_turn_values", threat_values)
    with variants.patch_variant(policy, mirror, actions=3, variant="a3"):
        first = mirror.build(0)
        second = mirror.build(1)
        ours = first.encode_obs(first.battle, first.our_side_idx)
        assert policy.top_joint_actions(ours, mask, 0, space, limit=24)[0] == pairs
        other = second.encode_obs(Battle(1), second.opp_side_idx)
        assert policy.top_joint_actions(other, mask, 0, space, limit=24)[0] == pairs
        opp = first.encode_obs(first.battle, first.opp_side_idx)
        chosen, priors, value = policy.top_joint_actions(opp, mask, 0, space, limit=24)
        assert chosen == [pairs[0], pairs[1], pairs[3]]
        np.testing.assert_array_equal(priors, probabilities[[0, 1, 3]])
        assert value == 0.25

    assert calls == [24, 24, 36]
    assert policy.top_joint_actions == original_rank
    assert mirror.build == original_build
    assert "encode_obs" not in vars(first)
    assert "encode_obs" not in vars(second)


def test_shallow_screen_forks_with_common_seed_and_batches_only_our_leaf_views(monkeypatch):
    forks = []
    seed = (1, 2, 3, 4)

    class Clone:
        turn = 3
        over = False
        winner = None

        def request_kind(self, side):
            return "move"

        def submit(self, side, wire):
            if side == 0:
                assert wire == "our choice"
            elif wire != "continue":
                self.over = True
                self.winner = 1 if wire == "lose" else None

    class Root:
        our_side_idx = 0
        opp_side_idx = 1

        def __init__(self):
            self.battle = SimpleNamespace(fork=self.fork)

        def fork(self, *, seed):
            forks.append(seed)
            return Clone()

        def encode_obs(self, clone, side):
            assert not clone.over and side == 0
            return np.array([0.3])

    def values(policy, observations):
        np.testing.assert_array_equal(observations, [[0.3], [0.3]])
        return np.array([-0.4, 0.6])

    monkeypatch.setattr(variants.search, "_batch_resolve_forced_switches", lambda *_: None)
    monkeypatch.setattr(variants.search, "_batched_values_from_obs", values)
    replies = ["continue", "lose", "tie", "continue"]
    values = variants._one_turn_values(Root(), "our choice", replies, None, None, seed)
    np.testing.assert_array_equal(values, [-0.4, -1.0, 0.0, 0.6])
    assert forks == [seed] * len(replies)
