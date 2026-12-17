"""Only the new public-history projection may receive the experimental rate."""

import pytest

from offline.evaluate_md_waves import CHAMP
from selfplay import train_v5_campaign as campaign
from selfplay import train_v5_history_rate as experiment


@pytest.mark.skipif(not CHAMP.exists(), reason="Local reference checkpoint required")
def test_learning_rate_isolated_after_optimizer_reload(tmp_path):
    model, original, _ = campaign.restore(tmp_path, "v5", {}, "cpu")
    control = {id(p): group["lr"] for group in original.param_groups for p in group["params"]}
    opt = experiment.optimizer(model)
    rates = {id(p): group["lr"] for group in opt.param_groups for p in group["params"]}
    assert rates.keys() == control.keys() == {id(p) for p in model.parameters()}
    assert {i for i, v in control.items() if v != rates[i]} == {
        id(p) for p in model.history_proj.parameters()
    }
    assert all(rates[id(p)] == control[id(p)] / 10 for p in model.history_proj.parameters())
    assert experiment.ROOT != experiment.CONTROL
    campaign.atomic(
        dict(
            config={},
            arm="v5",
            games=256,
            model=model.state_dict(),
            optimizer=opt.state_dict(),
            history=[dict(seed=campaign.SEED, games=256, kind="self", snapshot=None, steps=8)],
        ),
        tmp_path / "latest.pt",
    )
    restored, resumed, _ = experiment.restore(tmp_path, "v5", {}, "cpu")
    assert {id(p) for p in resumed.param_groups[-1]["params"]} == {
        id(p) for p in restored.history_proj.parameters()
    }
    assert resumed.param_groups[-1]["lr"] == 5e-5
