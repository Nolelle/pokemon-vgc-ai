"""Critical initialization, gradient flow and move-order invariants for V5.3."""

import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_MON_WIDTH, RICH_OBS_SIZE, RustFactoredPolicy
from vgc.rl.v53 import V53


@pytest.fixture
def inputs():
    pytest.importorskip("pikapro")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(53)
        base = RustFactoredPolicy(width=64, layers=1).eval()
        obs = torch.zeros((2, CONTEXT_OBS_SIZE))
        mons = obs[:, : 12 * RICH_MON_WIDTH].reshape(2, 12, RICH_MON_WIDTH)
        mons[..., 0] = torch.arange(1, 13)
        mons[..., 8] = 1
        mons[:, [0, 1, 6, 7], 3] = torch.tensor([1, 2, 1, 2], dtype=obs.dtype)
        mons[:, 0, 4:8] = torch.tensor([1, 2, 3, 4], dtype=obs.dtype)
        mons[:, 1, 4:8] = torch.tensor([5, 6, 7, 8], dtype=obs.dtype)
        mons[:, 0, 66:70] = torch.tensor([0.1, 0.2, 0.5, 0.7])
        mons[:, 1, 70:74] = torch.tensor([0.0, 0.0, 1.0, 0.0])
        order = obs[:, V5_OBS_SIZE:].reshape(2, 2, 2, 3, 2)
        order[:, 0, 1, 0, 0] = 1
        order[:, 1, 0, 0, 1] = 1
        yield base, obs
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def test_exact_champion_outputs_and_direct_order_prior(inputs):
    base, obs = inputs
    raw = obs[:, :RICH_OBS_SIZE]
    reference = base.encode_board(raw)
    a0 = torch.tensor([0, 40])
    for arm in ("v4", "v53"):
        model = V53(base, arm).eval()
        enc = model.encode_board(obs)
        assert torch.equal(model.slot0_logits(enc), base.slot0_logits(reference))
        assert torch.equal(model.slot1_logits(enc, a0), base.slot1_logits(reference, a0))
        assert all(
            torch.equal(actual, expected)
            for actual, expected in zip(
                model.value_from_context(enc.context),
                base.value_from_context(reference.context),
                strict=True,
            )
        )
        assert torch.equal(
            model.preview_logits(model.encode_board(raw)), base.preview_logits(reference)
        )
        assert model.opponent_logits(enc).shape == (2, 2, 3)
        assert model.order_logits(enc).shape == (2, 2, 2)
        masked = obs.clone()
        masked[:, RICH_OBS_SIZE:] = 0
        delta = model.order_logits(enc) - model.order_logits(model.encode_board(masked))
        expected = torch.tensor([[0.0, 2.0], [-2.0, 0.0]]) if arm == "v53" else torch.zeros(2, 2)
        torch.testing.assert_close(delta, expected.expand_as(delta))
        with pytest.raises(ValueError, match="ContextOrder"):
            model.encode_board(obs[:, :V5_OBS_SIZE])

    control = V53(base, "v4").eval()
    control.token_order.weight.fill_(1)
    control.move_delta[-1].weight.fill_(1)
    assert torch.equal(
        control.slot0_logits(control.encode_board(obs)), base.slot0_logits(reference)
    )


def test_auxiliary_and_action_losses_train_the_board(inputs):
    base, obs = inputs
    model = V53(base, "v53")
    enc = model.encode_board(obs)
    order = model.order_logits(enc)
    opponent = model.opponent_logits(enc)
    a0 = torch.tensor([0, 40])
    policy = model.slot0_logits(enc).mean() + model.slot1_logits(enc, a0).mean()
    order_loss = binary_cross_entropy_with_logits(order, torch.zeros_like(order))
    opponent_loss = cross_entropy(opponent.flatten(0, 1), torch.tensor([0, 1, 2, 0]))
    transformer = base.board.layers[0].linear1.weight
    (policy_grad,) = torch.autograd.grad(policy, (transformer,), retain_graph=True)
    (order_grad,) = torch.autograd.grad(order_loss, (transformer,), retain_graph=True)
    (opponent_grad,) = torch.autograd.grad(opponent_loss, (transformer,), retain_graph=True)
    assert all(
        torch.isfinite(g).all() and g.abs().sum() > 0
        for g in (policy_grad, order_grad, opponent_grad)
    )
    (policy + order_loss + opponent_loss).backward()
    for param in (model.token_order.weight, model.move_delta[-1].weight, model.order_prior.weight):
        assert (
            param.grad is not None
            and torch.isfinite(param.grad).all()
            and param.grad.abs().sum() > 0
        )


@torch.no_grad()
def test_learned_move_adjustment_follows_move_and_first_action(inputs):
    base, obs = inputs
    model = V53(base, "v53").eval()
    model.move_delta[-1].weight.normal_(std=0.02)
    model.token_order.weight.normal_(std=0.02)
    permutation = [2, 0, 3, 1]
    shuffled = obs.clone()
    for start in (4, 66, 70):
        for mon in (0, 1):
            off = mon * RICH_MON_WIDTH + start
            shuffled[:, off : off + 4] = obs[:, off : off + 4][:, permutation]
    original = model.encode_board(obs)
    moved = model.encode_board(shuffled)
    # Original move 0 is now move 1, retaining its target / Mega variant.
    old_pick, new_pick = torch.tensor([3, 3]), torch.tensor([13, 13])
    for old, new in (
        (model.slot0_logits(original), model.slot0_logits(moved)),
        (model.slot1_logits(original, old_pick), model.slot1_logits(moved, new_pick)),
    ):
        torch.testing.assert_close(
            old[:, :40].reshape(2, 4, 10)[:, permutation], new[:, :40].reshape(2, 4, 10)
        )
        torch.testing.assert_close(old[:, 40:], new[:, 40:])
