"""Invariants for the pre-transformer public order experiment."""

from dataclasses import fields

import pytest
import torch

from vgc.rl.order_policy import OrderPolicy, prior_order
from vgc.rl.public_history import HISTORY_MON_WIDTH, ORDER_START, V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_MON_WIDTH, RICH_OBS_SIZE, RustFactoredPolicy


@pytest.fixture(scope="module")
def base():
    pytest.importorskip("pikapro")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        yield RustFactoredPolicy(width=64, layers=1).eval().requires_grad_(False)
    finally:
        torch.set_num_threads(threads)


@pytest.fixture
def board():
    obs = torch.zeros(2, V5_OBS_SIZE)
    mons = obs[:, : 12 * RICH_MON_WIDTH].reshape(2, 12, RICH_MON_WIDTH)
    mons[..., 0] = torch.arange(1, 13)
    mons[..., 8] = 1
    mons[:, [2, 4, 7, 9], 3] = torch.tensor([1, 2, 1, 2], dtype=obs.dtype)
    hist = obs[:, RICH_OBS_SIZE:-1].reshape(2, 12, HISTORY_MON_WIDTH)
    hist[:, 4, ORDER_START + 2] = 1
    hist[:, 7, ORDER_START + 3] = -1
    return obs


def without_order(obs):
    blank = obs.clone()
    hist = blank[:, RICH_OBS_SIZE:-1].reshape(len(obs), 12, HISTORY_MON_WIDTH)
    hist[..., ORDER_START : ORDER_START + 4] = 0
    return blank


def test_order_features_follow_living_active_pair(board):
    expected = torch.zeros(2, 2, 2, 2)
    expected[:, 1, 0, 1] = 1
    assert torch.equal(prior_order(board), expected)
    board[0, 7 * RICH_MON_WIDTH + 11] = 1  # Fainted opposing active.
    board[1, 4 * RICH_MON_WIDTH + 3] = 0  # Own matched actor no longer active.
    assert not prior_order(board).any()


@torch.no_grad()
def test_matched_order_arms_start_at_base_and_only_ablate_order(base, board):
    plain = base.encode_board(board[:, :RICH_OBS_SIZE])
    blank = without_order(board)
    other_history = board.clone()
    other_history[:, RICH_OBS_SIZE + 4 * HISTORY_MON_WIDTH] = 42
    for arm in ("A", "B", "C"):
        model = OrderPolicy(base, arm).eval()
        encoded = model.encode_board(board)
        assert all(
            torch.equal(getattr(plain, f.name), getattr(encoded, f.name)) for f in fields(plain)
        )
        assert model.order_logits(encoded).shape == (2, 2, 2)
        assert torch.equal(base.slot0_logits(plain), base.slot0_logits(encoded))
        first = torch.tensor([0, 40])
        assert torch.equal(base.slot1_logits(plain, first), base.slot1_logits(encoded, first))
        assert torch.equal(
            base.value_from_context(plain.context)[0], base.value_from_context(encoded.context)[0]
        )
        with pytest.raises(ValueError, match="public v5"):
            model.encode_board(board[:, :RICH_OBS_SIZE])

        model.pair_delta[-1].weight.fill_(0.01)
        visible = model.encode_board(board)
        masked = model.encode_board(blank)
        assert torch.equal(visible.context, model.encode_board(other_history).context)
        for name in ("active1", "foe0", "context"):
            assert torch.equal(getattr(visible, name), getattr(masked, name)) == (arm == "A")


def test_order_loss_reaches_encoder_and_pair_axes_follow_roster(base, board):
    model = OrderPolicy(base, "C").eval()
    model.order_logits(model.encode_board(board)).sum().backward()
    assert model.pair_delta[-1].weight.grad.abs().sum() > 0

    # Pick a nonzero residual so this also checks that comparisons attach to
    # the right Pokémon when their storage rows change within either team.
    with torch.no_grad():
        model.pair_delta[-1].weight.fill_(0.01)
        reordered = board.clone()
        permutation = [4, 5, 1, 0, 2, 3, 9, 11, 7, 8, 6, 10]
        mons = slice(0, 12 * RICH_MON_WIDTH)
        hist = slice(RICH_OBS_SIZE, -1)
        for section in (mons, hist):
            reordered[:, section] = board[:, section].reshape(2, 12, -1)[:, permutation].flatten(1)
        a = model.encode_board(board)
        b = model.encode_board(reordered)
        torch.testing.assert_close(a.own_tokens[:, permutation[:6]], b.own_tokens)
        torch.testing.assert_close(model.order_logits(a), model.order_logits(b))
