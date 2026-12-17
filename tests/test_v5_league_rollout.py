"""Keep frozen-opponent choices aligned with learner-only training rows."""

from collections import defaultdict
from types import SimpleNamespace

import torch

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from selfplay import v5_league_rollout
from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE


class ProbePolicy:
    def __init__(self, space, preview, value):
        self.space = space
        self.preview = preview
        self.value = value
        self.slot_rows = 0

    def encode_board(self, obs):
        assert not torch.is_grad_enabled()
        assert obs.size(1) in (RICH_OBS_SIZE, CONTEXT_OBS_SIZE)
        return SimpleNamespace(context=obs)

    def preview_logits(self, enc):
        assert enc.context.size(1) == RICH_OBS_SIZE
        scores = enc.context.new_full((len(enc.context), self.space.preview_size), -1000)
        scores[:, self.preview] = 0
        return scores

    def slot0_logits(self, enc):
        assert enc.context.size(1) == CONTEXT_OBS_SIZE
        self.slot_rows += len(enc.context)
        scores = enc.context.new_zeros((len(enc.context), self.space.slot_size))
        scores[:, self.space.switch_base :] = -1000
        return scores

    def slot1_logits(self, enc, a0):
        assert len(a0) == len(enc.context)
        scores = enc.context.new_zeros((len(enc.context), self.space.slot_size))
        scores[:, self.space.switch_base :] = -1000
        return scores

    def value_from_context(self, context):
        assert self.value is not None
        values = context.new_full((len(context),), self.value)
        return values, values


def test_symmetric_rollout_delegates_without_altering_rows(monkeypatch):
    request = (object(), object(), 10, 123, "cpu")
    result = object()

    def symmetric(*args):
        assert args == request
        return result

    monkeypatch.setattr(v5_league_rollout.v53_rollout, "collect", symmetric)
    assert v5_league_rollout.collect(*request) is result


def test_league_routes_seats_and_aligns_replies_with_real_battles(monkeypatch):
    space = leads(OWN_TEAM, FOE_TEAM).space
    learner = ProbePolicy(space, preview=0, value=0.5)
    opponent = ProbePolicy(space, preview=1, value=None)
    original_battle = v5_league_rollout.pikapro.Battle
    battles = []

    class RecordedBattle:
        def __init__(self, *args, **kwargs):
            self.battle = original_battle(*args, **kwargs)
            self.preview = {}
            self.turns = defaultdict(list)
            battles.append(self)

        def __getattr__(self, name):
            return getattr(self.battle, name)

        def submit(self, side, choice):
            kind = self.request_kind(side)
            if kind == "team_preview":
                self.preview[side] = choice
            else:
                self.turns[side].append((self.turn, kind, choice))
            return self.battle.submit(side, choice)

    monkeypatch.setattr(v5_league_rollout.pikapro, "Battle", RecordedBattle)
    pool = [(OWN_TEAM, 1), (FOE_TEAM, 1)]
    count = 4
    r, pv = v5_league_rollout.collect(learner, pool, count, 21, "cpu", opponent=opponent)

    assert pv["game"].tolist() == [0, 1, 2, 3]
    assert pv["side"].tolist() == [0, 1, 0, 1]
    assert pv["actions"].tolist() == [learner.preview] * count
    assert torch.equal(r["side"], r["game"] % 2)
    assert r["masks"].gather(-1, r["actions"].unsqueeze(-1)).all()
    assert torch.all(r["value"] == learner.value)
    assert learner.slot_rows == len(r["obs"])
    assert all(t.device.type == "cpu" and not t.requires_grad for t in (*r.values(), *pv.values()))

    saw_forced = False
    saw_simultaneous = False
    for game, battle in enumerate(battles):
        side = game % 2
        for seat, policy in ((side, learner), (1 - side, opponent)):
            assert battle.preview[seat] == str(space.decode(space.joint_size + policy.preview))
        expected = 0 if battle.winner is None else 1 if battle.winner == side else -1
        assert pv["target"][game] == expected
        rows = (r["game"] == game).nonzero().flatten()
        replies = {turn: choice for turn, kind, choice in battle.turns[1 - side] if kind == "move"}
        for row, (turn, kind, _) in zip(rows, battle.turns[side], strict=True):
            assert r["target"][row] == expected
            labels = [-1, -1]
            if kind == "move" and turn in replies:
                saw_simultaneous = True
                classes = {"move": 0, "switch": 1, "pass": 2}
                labels = [classes[s.strip().split()[0]] for s in replies[turn].split(",")]
            if kind == "force_switch":
                saw_forced = True
                assert torch.all(r["labels"][row] == -1)
            assert r["opponent"][row].tolist() == labels
    assert opponent.slot_rows == sum(len(b.turns[1 - g % 2]) for g, b in enumerate(battles))
    assert saw_forced and saw_simultaneous


def test_long_battles_finish_with_real_rewards_in_both_collectors():
    space = leads(OWN_TEAM, FOE_TEAM).space

    class LongGame(ProbePolicy):
        def slot0_logits(self, enc):
            scores = super().slot0_logits(enc)
            self.turns = getattr(self, "turns", 0) + 1
            if self.turns <= 105:
                scores[:, space.switch_base : space.pass_index] = 1000
            return scores

        def slot1_logits(self, enc, a0):
            scores = super().slot1_logits(enc, a0)
            if self.turns <= 105:
                scores[:, space.switch_base : space.pass_index] = 1000
            return scores

    for opponent in (None, LongGame(space, 1, None)):
        model = LongGame(space, 0, 0.5)
        rows, preview = v5_league_rollout.collect(
            model, [(OWN_TEAM, 1), (FOE_TEAM, 1)], 1, 21, "cpu", opponent=opponent
        )
        assert model.turns > 100
        assert torch.equal(rows["target"], preview["target"][rows["side"]])
        assert rows["masks"].gather(-1, rows["actions"].unsqueeze(-1)).all()
