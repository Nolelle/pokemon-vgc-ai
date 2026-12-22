"""Critical V5 teacher contracts: hidden-set invariance and independent optimizer state."""

from pathlib import Path

import numpy as np
import pytest
import torch

from selfplay.train_v5_history_rate import optimizer
from selfplay.v5_teacher import continuation_optimizer, train_distill
from selfplay.v5_teacher_data import (
    PublicGame,
    SearchBudget,
    agreement,
    joint_target,
    map_search_result,
)
from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v5_live import V5LivePolicy


TEAM = Path("teams/md_ladder_01.packed.txt")


def test_public_teacher_invariant_to_unrevealed_opponent_move():
    torch.manual_seed(17)
    model = V5LivePolicy(
        CampaignPolicy(RustFactoredPolicy(width=64, layers=2), "v5").eval(), arm_label="C"
    )
    team = TEAM.read_text().strip()
    variant = team.replace(
        "HyperVoice,DracoMeteor,Tailwind,Protect", "HyperVoice,DracoMeteor,Tailwind,Substitute"
    )
    assert team != variant
    budget = SearchBudget(worlds=2, actions=2, seeds=1, iterations=20, rollout_turns=0)
    with ReplicaRustWorker() as worker:
        games = [
            PublicGame(worker, f"teacher-leak-{i}", [team, opponent], [1, 2, 3, 4], budget)
            for i, opponent in enumerate((team, variant))
        ]
        for game in games:
            game.step({0: "team 1234", 1: "team 1234"})
        # The hidden move really differs in the opposing player's private observation.
        assert not np.array_equal(games[0].battle.encode_rich(1), games[1].battle.encode_rich(1))
        obs = [g.observation(0)[0] for g in games]
        assert obs[0].shape == (CONTEXT_OBS_SIZE,)
        np.testing.assert_array_equal(*obs)
        outputs = [g.search(0, model, np.random.default_rng(99)) for g in games]
        mapped = [
            map_search_result(g, 0, *output) for g, output in zip(games, outputs, strict=True)
        ]
        assert mapped[0] is not None
        assert mapped[0] == mapped[1]
        assert outputs[0][0].value == pytest.approx(outputs[1][0].value)
        actions, probs, weight = agreement(mapped)
        obs0, mask, min_switches, mapping = games[0].observation(0)
        target = joint_target(
            games[0], 0, obs0, mask, min_switches, mapping, actions, probs, outputs[0][0].value
        )
        assert weight == pytest.approx(1.0)
        assert target["probabilities"].sum() == pytest.approx(1.0)
        # All candidate pairs remain legal after translating mirror request order.
        assert target["mask0"][target["pairs"][:, 0]].all()
        assert target["mask1"][np.arange(len(actions)), target["pairs"][:, 1]].all()
        assert (
            map_search_result(games[0], 0, outputs[0][0], {**outputs[0][1], "cancelled": True})
            is None
        )
        for game in games:
            game.close()
    # Exercise the sparse conditional objective with the real teacher target.
    stats = train_distill(
        model,
        torch.optim.AdamW(model.parameters(), lr=1e-5),
        [dict(target=target, weight=1.0)] * 8,
        17,
    )
    assert stats["steps"] == 8 and np.isfinite(stats["loss"])


def test_optimizer_moments_are_independent():
    torch.manual_seed(23)
    model = CampaignPolicy(RustFactoredPolicy(width=32, layers=6), "v5")
    opt = optimizer(model)
    p = opt.param_groups[0]["params"][0]
    p.square().mean().backward()
    opt.step()
    source = dict(optimizer=opt.state_dict(), depth=6)
    a = continuation_optimizer(model, source)
    b = continuation_optimizer(model, source)
    saved = b.state[p]["exp_avg"].clone()
    a.state[p]["exp_avg"].add_(1)
    torch.testing.assert_close(b.state[p]["exp_avg"], saved, rtol=0, atol=0)
    torch.testing.assert_close(opt.state[p]["exp_avg"], saved, rtol=0, atol=0)
