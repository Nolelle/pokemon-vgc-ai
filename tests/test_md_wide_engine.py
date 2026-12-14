from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pikapro
import pytest

from offline import md_wide_engine as wide
from offline.audit_ladder_decisions import rollout_values

SEEDS = [(10, 12, 22, 35), (11, 31, 17, 9), (77, 8, 5, 6)]


def test_wide_values_match_existing_rollouts_with_small_seed_batches(monkeypatch):
    def first_legal_actions(policy, space, obs, masks, min_switches):
        first = masks[:, : space.slot_size].argmax(axis=1)
        second = space.pair_mask(masks, min_switches, first).argmax(axis=1)
        return first.tolist(), second.tolist()

    class Policy:
        def values_from_obs(self, obs):
            mons = obs[:, : 12 * wide.search.RICH_MON_WIDTH].reshape(
                len(obs), 12, wide.search.RICH_MON_WIDTH
            )
            return (mons[:, :6, 15].sum(axis=1) - mons[:, 6:, 15].sum(axis=1)) / 6

    monkeypatch.setattr(wide.search, "_batched_argmax_actions", first_legal_actions)
    teams = Path(__file__).resolve().parents[1] / "teams"
    packed = [(teams / f"md_ladder_0{i}.packed.txt").read_text().strip() for i in (1, 2)]
    space = pikapro.ActionSpace("championsvgc")
    policy = Policy()
    batches = []
    all_jobs = []
    want = []
    for side in (0, 1):
        battle = pikapro.Battle("championsvgc", packed, seed=SEEDS[0], log=False)
        battle.submit(0, "team 1234")
        battle.submit(1, "team 1234")
        root = wide.search.RustWorldRoot(
            battle, side, 1 - side, [None] * 6, [None] * 6, [[] for _ in range(6)]
        )
        own = [str(battle.legal_choices(side)[i]) for i in (0, 4)]
        opponent = [str(battle.legal_choices(1 - side)[i]) for i in (0, 4)]
        want.extend(rollout_values(root, own, opponent, policy, space, SEEDS, 1).ravel())
        all_jobs.extend((root, our_wire, their_wire) for our_wire in own for their_wire in opponent)

    resolve = wide.search._batch_resolve_forced_switches

    def record_size(clones, *args):
        batches.append(len(clones))
        return resolve(clones, *args)

    monkeypatch.setattr(wide.search, "_batch_resolve_forced_switches", record_size)
    actual = wide.evaluate(iter(all_jobs), policy, space, iter(SEEDS), batch_size=2)
    np.testing.assert_allclose(actual, want, atol=1e-10)
    assert max(batches) == 2
    assert np.ptp(actual) > 0


@pytest.mark.parametrize("rollout_turns", [0, 1])
def test_perish_extension_only_reaches_affected_active_pokemon(monkeypatch, rollout_turns):
    class Clone:
        def __init__(self):
            self.turn = 0
            self.over = False
            self.winner = None

        def request_kind(self, side):
            return "wait" if side == 0 else "move"

        def submit(self, side, wire):
            assert side == 1
            self.effect = wire
            self.turn += 1

    def advance(clones, roots, policy, space):
        for clone in clones:
            clone.turn += 1
            if clone.effect == "active" and clone.turn == 4:
                clone.over = True
                clone.winner = 1

    def encode(clone, side):
        assert side == 0
        obs = np.zeros(12 * wide.search.RICH_MON_WIDTH)
        obs[10] = clone.effect in {"active", "fainted"}
        obs[11] = clone.effect == "fainted"
        obs[80] = 3
        obs[0] = clone.turn / 10
        return obs

    monkeypatch.setattr(wide.search, "_batch_step_policy_rollout", advance)
    monkeypatch.setattr(wide.search, "_batch_resolve_forced_switches", lambda *_: None)
    monkeypatch.setattr(wide.search, "_batched_values_from_obs", lambda policy, obs: obs[:, 0])
    root = SimpleNamespace(
        battle=SimpleNamespace(fork=lambda seed: Clone()),
        our_side_idx=0,
        opp_side_idx=1,
        encode_obs=encode,
    )
    jobs = [(root, "<wait>", effect) for effect in ("active", "fainted", "bench")]
    results = wide.evaluate(jobs, None, None, SEEDS[:1], rollout_turns=rollout_turns)
    unextended = (1 + rollout_turns) / 10
    np.testing.assert_array_equal(results, [-1.0, unextended, unextended])


def test_deadline_expiring_inside_batch_returns_no_partial_values(monkeypatch):
    clock = 0.0

    def score(*args):
        nonlocal clock
        clock = 2.0
        return [0.0]

    monkeypatch.setattr(wide, "_evaluate_batch", score)
    monkeypatch.setattr(wide, "monotonic", lambda: clock)
    with pytest.raises(TimeoutError, match="deadline"):
        wide.evaluate([(None, "move 1", "move 1")], None, None, SEEDS[:1], deadline=1.0)
