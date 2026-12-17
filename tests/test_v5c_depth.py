"""Identity at expansion and trainability of both extra residual blocks."""

import pytest
import torch

from offline.evaluate_md_waves import CHAMP
from selfplay.train_v5c_depth import base, extend, opponent, PARENT_BATCHES


@pytest.mark.skipif(not CHAMP.exists(), reason="Local reference checkpoint required")
def test_extra_attention_blocks_preserve_parent_and_receive_gradients():
    torch.set_num_threads(1)
    model = base.make("C", "cpu", base.SEEDS[0])
    opt = base.optimizer(model)
    x = torch.randn(3, 13, 256)
    expected = model.base.board(x).detach()
    extend(model, opt, 42)
    actual = model.base.board(x)
    torch.testing.assert_close(actual, expected)
    actual.square().mean().backward()
    assert {id(p) for g in opt.param_groups for p in g["params"]} == {
        id(p) for p in model.parameters()
    }
    for block in model.base.board.layers[6:]:
        for projection in (block.self_attn.out_proj, block.linear2):
            assert projection.weight.grad.abs().sum() > 0
    opt.step()
    assert not torch.equal(model.base.board(x), expected)


def test_continuation_uses_existing_opponents_and_new_draws():
    assert PARENT_BATCHES == list(base.schedule())[-1][0] + 1
    for seed in base.SEEDS:
        assert all(opponent(seed, i) in (*base.STOPS, None, 0) for i in range(500))
