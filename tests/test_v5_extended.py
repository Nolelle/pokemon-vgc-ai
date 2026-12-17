"""Protect the intervention across training and frozen league reloads."""

import pytest
import torch

from offline.evaluate_md_waves import CHAMP
from selfplay import train_v5_extended as extended


def test_campaign_covers_early_and_late_snapshots():
    seen = {0}
    for i, n, b in extended.schedule():
        _, opponent = extended.opponent_at(i, n - b, extended.SEEDS[0])
        assert opponent is None or opponent in seen
        if n in extended.STOPS:
            seen.add(n)
    assert n == extended.TOTAL
    assert set(extended.STAGES) <= seen


@pytest.mark.skipif(not CHAMP.exists(), reason="Local reference checkpoint required")
def test_move_scale_survives_snapshot(tmp_path):
    torch.set_num_threads(1)
    config = {"seed": extended.SEEDS[0]}
    for arm, factor in (("B", 1.0), ("C", 0.1), ("D", 0.0)):
        model = extended.make(arm, "cpu", config["seed"])
        layer = model.history_proj
        x = torch.randn(4, layer.in_features, requires_grad=True)
        with torch.no_grad():
            layer.weight.normal_()
        expected = torch.nn.functional.linear(
            torch.cat((factor * x[:, :512], x[:, 512:]), 1), layer.weight
        )
        torch.testing.assert_close(layer(x), expected)
        layer(x).sum().backward()
        assert bool(layer.weight.grad[:, :512].any()) == bool(factor)
        assert layer.weight.grad[:, 512:].any()
        (tmp_path / arm).mkdir()
        extended.atomic(
            dict(config=config, arm=arm, games=256, model=model.state_dict()),
            tmp_path / arm / "policy_256.pt",
        )
        frozen = extended.snapshot(tmp_path, arm, 256, config, "cpu")
        torch.testing.assert_close(frozen.history_proj(x), expected)
