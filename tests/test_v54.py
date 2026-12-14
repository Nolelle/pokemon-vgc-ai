"""Invariants for the V5.4 coordination experiment."""

import pytest
import torch

from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.public_history import HISTORY_MON_WIDTH, ORDER_START, OUTCOME_START, V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_MON_WIDTH, RICH_OBS_SIZE, RustFactoredPolicy
from vgc.rl.v53 import V53
from vgc.rl.v54 import Scorer, features


@pytest.fixture
def inputs():
    pytest.importorskip("pikapro")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(54)
        model = V53(RustFactoredPolicy(width=64, layers=1), "v53").eval()
        obs = torch.zeros(2, CONTEXT_OBS_SIZE)
        mons = obs[:, : 12 * RICH_MON_WIDTH].reshape(2, 12, RICH_MON_WIDTH)
        mons[..., 0] = torch.arange(1, 13)
        mons[..., 8] = 1
        mons[:, [0, 1, 6, 7], 3] = torch.tensor([1, 2, 1, 2], dtype=obs.dtype)
        mons[:, 0, 4:8] = torch.arange(1, 5)
        mons[:, 1, 4:8] = torch.arange(5, 9)
        mons[:, 1, 66:70] = torch.tensor([1, 0.7, 0.3, 0])
        actions = torch.tensor([[[1, 3], [1, 4], [43, 12], [43, 42]]]).expand(2, -1, -1)
        yield model, obs, actions
    finally:
        torch.set_num_threads(threads)


def test_features_follow_candidates_and_semantics(inputs):
    model, obs, actions = inputs
    x = features(model, obs, actions)
    assert x.shape[:2] == (2, 4)
    assert x.dtype == torch.float32 and x.device.type == "cpu" and not x.requires_grad
    assert torch.isfinite(x).all()
    assert not torch.equal(x[:, 0], x[:, 1])  # changing only the move target
    assert not torch.equal(x[:, 2], x[:, 3])  # move versus switch

    order = [2, 0, 3, 1]
    torch.testing.assert_close(features(model, obs, actions[:, order]), x[:, order])
    for joint in (True, False):
        scorer = Scorer(x.size(-1), joint=joint)
        y = scorer(x)
        assert y.shape == (2, 4)
        torch.testing.assert_close(scorer(x[:, order]), y[:, order])
        y.square().mean().backward()
        assert all(p.grad is not None for p in scorer.parameters())

    # Reorder two bench rows and two move rows without changing the actual actions.
    reordered = obs.clone()
    mons = reordered[:, : 12 * RICH_MON_WIDTH].reshape(2, 12, RICH_MON_WIDTH)
    mons[:, [3, 4]] = mons[:, [4, 3]].clone()
    for off in (4, 66, 70):
        mons[:, 1, [off, off + 1]] = mons[:, 1, [off + 1, off]].clone()
    remapped = actions.clone()
    remapped[:, 2:, 0] = 44
    remapped[:, :2, 1] += 10
    remapped[:, 2, 1] -= 10
    torch.testing.assert_close(features(model, reordered, remapped), x, atol=2e-6, rtol=2e-5)


def test_additive_scorer_has_no_partner_action_input(inputs):
    model, obs, _ = inputs
    rectangle = torch.tensor([[[1, 3], [1, 4], [43, 3], [43, 4]]]).expand(2, -1, -1)
    x = features(model, obs, rectangle)
    scorer = Scorer(x.size(-1), joint=False)
    state, first, second = x.split(
        (scorer.state_width, scorer.action_width, scorer.action_width), -1
    )
    assert torch.equal(state[:, :1].expand_as(state), state)
    assert torch.equal(first[:, 0], first[:, 1]) and torch.equal(first[:, 2], first[:, 3])
    assert torch.equal(second[:, 0], second[:, 2]) and torch.equal(second[:, 1], second[:, 3])
    a, b, c, d = scorer(x).unbind(-1)
    torch.testing.assert_close(b - a, d - c)


def test_order_ablation_erases_derived_order_but_preserves_visible_action_history(inputs):
    model, obs, actions = inputs
    obs[:, RICH_OBS_SIZE + OUTCOME_START] = 1
    amended = obs.clone()
    amended[:, RICH_OBS_SIZE + ORDER_START : RICH_OBS_SIZE + HISTORY_MON_WIDTH] = 1
    amended[:, V5_OBS_SIZE] = 1
    assert not torch.equal(features(model, amended, actions), features(model, obs, actions))
    expected = features(model, obs, actions, erase_order=True)
    saved = amended.clone()
    torch.testing.assert_close(features(model, amended, actions, erase_order=True), expected)
    assert torch.equal(amended, saved)
    amended[:, RICH_OBS_SIZE + OUTCOME_START] = 0
    assert not torch.equal(features(model, amended, actions, erase_order=True), expected)
