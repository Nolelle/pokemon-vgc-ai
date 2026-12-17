"""Critical invariants of the frozen checkpoint interventions."""

import torch
from offline.v5_mechanism import change
from offline.v5_projection_probe import inputs
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.rust_policy import RICH_OBS_SIZE


def test_history_masks_partition_the_inputs_without_touching_board_or_context():
    x = torch.arange(2 * CONTEXT_OBS_SIZE, dtype=torch.float).reshape(2, -1)
    before = x.clone()
    a, b = change(x, "no_moves"), change(x, "moves_only")
    assert torch.equal(a + b, x + change(x, "off"))
    for mode in ("no_moves", "moves_only", "off", "no_eligible", "no_attempt", "no_own", "no_foe"):
        y = change(x, mode)
        assert torch.equal(y[:, :RICH_OBS_SIZE], x[:, :RICH_OBS_SIZE])
        assert torch.equal(y[:, V5_OBS_SIZE:], x[:, V5_OBS_SIZE:])
    assert torch.equal(before, x)
    h = a[:, RICH_OBS_SIZE : V5_OBS_SIZE - 1].view(2, 12, 18)
    assert not h[:, :, :2].any()
    assert torch.all(h[:, :, 2:] != 0)


def test_deduplication_preserves_distinct_or_missing_moves():
    x = torch.zeros(1, CONTEXT_OBS_SIZE)
    pairs = x[:, RICH_OBS_SIZE : V5_OBS_SIZE - 1].view(12, 18)[:4, :2]
    pairs.copy_(torch.tensor([[8, 8], [1, 8], [9, 0], [0, 2]]))
    result = inputs(x, "one_copy")[:, RICH_OBS_SIZE : V5_OBS_SIZE - 1].view(12, 18)
    assert result[:4, :2].tolist() == [[0, 8], [1, 8], [9, 0], [0, 2]]
    assert pairs[0, 0] == 8
