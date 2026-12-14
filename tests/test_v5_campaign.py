"""Check matched initialization and the public boundary of the new model path."""

import numpy as np
import pytest
import torch
from torch.nn.functional import binary_cross_entropy_with_logits, cross_entropy

from vgc.rl.context_order import ContextOrder
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import (
    RICH_MON_WIDTH,
    RICH_OBS_SIZE,
    RustFactoredPolicy,
    _NUM_MOVE_ACTIONS,
    _PASS_ACTION,
)
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v53 import V53


@pytest.fixture
def inputs():
    pytest.importorskip("pikapro")
    threads = torch.get_num_threads()
    torch.set_num_threads(1)
    try:
        torch.manual_seed(53)
        base = RustFactoredPolicy(width=64, layers=1)
        raw = np.zeros(RICH_OBS_SIZE, dtype=np.float32)
        mons = raw[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
        mons[:, 0] = np.arange(1, 13)
        mons[:, 8] = 1
        mons[[2, 3, 10, 6], 3] = [1, 2, 1, 2]
        mons[[2, 3], 4:8] = [[1, 2, 3, 4], [5, 6, 7, 8]]
        log = [
            "|switch|p1a: Gengar|Gengar|100/100",
            "|switch|p1b: Salamence|Salamence|100/100",
            "|switch|p2a: Pelipper|Pelipper|100/100",
            "|switch|p2b: Basculegion|Basculegion|100/100",
            "|-weather|RainDance|[from] ability: Drizzle",
            "|turn|1",
            "|move|p1a: Gengar|Sleep Talk|p1a: Gengar",
            "|move|p1a: Gengar|Shadow Ball|p2b: Basculegion|[from] move: Sleep Talk",
            "|-damage|p2b: Basculegion|75/100",
            "|move|p2a: Pelipper|Hydro Pump|p1b: Salamence",
            "|-miss|p2a: Pelipper|p1b: Salamence",
            "|cant|p1b: Salamence|par",
            "|-weather|RainDance|[upkeep]",
            "|turn|2",
        ]
        public = ContextOrder()
        public.observe(log)
        obs = torch.from_numpy(public.encode(raw, side=0)).repeat(2, 1)
        yield base, raw, log, obs
    finally:
        torch.set_num_threads(threads)


@torch.no_grad()
def test_champion_initial_outputs_and_v53_compatibility(inputs):
    base, _, _, obs = inputs
    base.eval()
    raw = obs[:, :RICH_OBS_SIZE]
    reference = base.encode_board(raw)
    a0 = torch.tensor([0, 40])
    for arm in ("v4", "v5"):
        model = CampaignPolicy(base, arm).eval()
        encoded = model.encode_board(obs)
        assert torch.equal(model.slot0_logits(encoded), base.slot0_logits(reference))
        assert torch.equal(model.slot1_logits(encoded, a0), base.slot1_logits(reference, a0))
        for out, expected in zip(
            model.value_from_context(encoded.context),
            base.value_from_context(reference.context),
            strict=True,
        ):
            assert torch.equal(out, expected)
        assert torch.equal(
            model.preview_logits(model.encode_board(raw)), base.preview_logits(reference)
        )
        with pytest.raises(ValueError, match="ContextOrder"):
            model.encode_board(obs[:, :V5_OBS_SIZE])

    legacy = V53(base, "v53").eval()
    legacy.token_order.weight.normal_(std=0.1)
    legacy.move_delta[-1].weight.normal_(std=0.1)
    missing, unexpected = model.load_state_dict(legacy.state_dict(), strict=False)
    assert missing == ["history_proj.weight"] and not unexpected
    old = legacy.encode_board(obs)
    new = model.encode_board(obs)
    for old_logits, new_logits in (
        (legacy.order_logits(old), model.order_logits(new)),
        (legacy.opponent_logits(old), model.opponent_logits(new)),
        (legacy.slot0_logits(old), model.slot0_logits(new)),
        (legacy.slot1_logits(old, a0), model.slot1_logits(new, a0)),
    ):
        assert torch.equal(old_logits, new_logits)


@torch.no_grad()
def test_trained_path_uses_public_history_with_actor_alignment(inputs):
    base, raw, log, obs = inputs
    base.eval()
    model = CampaignPolicy(base, "v5").eval()
    model.history_proj.weight.normal_(std=0.1)
    model.token_order.weight.normal_(std=0.1)
    control = CampaignPolicy(base, "v4").eval()
    control.load_state_dict(model.state_dict())
    masked = obs.clone()
    masked[:, RICH_OBS_SIZE:V5_OBS_SIZE] = 0
    assert not torch.allclose(model.encode_board(obs).context, model.encode_board(masked).context)
    masked[:, V5_OBS_SIZE:] = 0
    assert torch.equal(control.encode_board(obs).context, control.encode_board(masked).context)

    after = log.index("|-damage|p2b: Basculegion|75/100")
    for hp in ("98/132", "72/96"):
        public = ContextOrder()
        public.observe(
            [
                *log[:after],
                "|split|p2",
                f"|-damage|p2b: Basculegion|{hp}",
                *log[after:],
                '|request|{"side":{"pokemon":[{"item":"choicescarf"}]}}',
            ]
        )
        projected = torch.from_numpy(public.encode(raw, side=0)).repeat(2, 1)
        assert torch.equal(obs, projected)
        assert torch.equal(model.encode_board(obs).context, model.encode_board(projected).context)

    # Pokémon history follows the Pokémon row through an equivalent bench/active
    # permutation. Neither the active slots nor opponent comparisons move.
    perm = [2, 1, 0, 3, 4, 5, 10, 7, 8, 9, 6, 11]
    permuted = obs.clone()
    board_end = 12 * RICH_MON_WIDTH
    history_end = V5_OBS_SIZE - 1
    for start, end in ((0, board_end), (RICH_OBS_SIZE, history_end)):
        permuted[:, start:end] = obs[:, start:end].reshape(2, 12, -1)[:, perm].reshape(2, -1)
    current, moved = model.encode_board(obs), model.encode_board(permuted)
    torch.testing.assert_close(current.context, moved.context, atol=1e-6, rtol=1e-5)
    old_logits, new_logits = model.slot0_logits(current), model.slot0_logits(moved)
    switches = slice(_NUM_MOVE_ACTIONS, _PASS_ACTION)
    old_logits[:, switches] = old_logits[:, switches][:, perm[:6]]
    torch.testing.assert_close(old_logits, new_logits)


@pytest.mark.parametrize(
    "device",
    [
        "cpu",
        pytest.param(
            "mps",
            marks=pytest.mark.skipif(
                not torch.backends.mps.is_available(), reason="MPS unavailable"
            ),
        ),
    ],
)
def test_history_receives_policy_value_and_auxiliary_gradients(inputs, device):
    base, _, _, obs = inputs
    model = CampaignPolicy(base, "v5").to(device)
    model.train()
    encoded = model.encode_board(obs.to(device))
    order = model.order_logits(encoded)
    opponent = model.opponent_logits(encoded)
    a0 = torch.tensor([0, 40], device=device)
    value, _ = model.value_from_context(encoded.context)
    losses = (
        model.slot0_logits(encoded).mean() + model.slot1_logits(encoded, a0).mean(),
        value.mean(),
        binary_cross_entropy_with_logits(order, torch.zeros_like(order)),
        cross_entropy(opponent.flatten(0, 1), torch.tensor([0, 1, 2, 0], device=device)),
    )
    weight = model.history_proj.weight
    for loss in losses:
        (gradient,) = torch.autograd.grad(loss, (weight,), retain_graph=True)
        assert gradient.device.type == device
        assert torch.isfinite(gradient).all() and gradient.abs().sum() > 0
    optim = torch.optim.SGD(model.parameters(), lr=0.01)
    sum(losses).backward()
    optim.step()
    assert torch.isfinite(weight).all() and weight.abs().sum() > 0
