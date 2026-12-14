"""Control the two evidence boundaries used for interpreting the Mac order run."""

import torch

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.order_readout import Examples
from offline.order_skip_probe import design
from offline.order_tailwind_audit import WindAudit


def test_expired_wind_exposes_a_different_earlier_comparison():
    battle = leads(OWN_TEAM, FOE_TEAM)
    audit = WindAudit()
    audit.observe(battle.log("p1"))
    assert audit.evidence(1, 0) is None
    for turn in range(1, 6):
        start = len(battle.log("p1"))
        battle.submit(0, "move 2, move 1" if turn == 2 else "move 4, move 1")
        battle.submit(1, "move 2 2, move 4")
        audit.observe(battle.log("p1")[start:])
        if turn == 1:
            assert audit.evidence(1, 0) == (True, 0, -1)
        elif turn < 5:
            assert audit.evidence(1, 0) == (True, 1, 1)
    # The ordinary tracker remembers the last boosted order. The diagnostic also
    # retains the previous comparison in the current field state.
    assert audit.evidence(1, 0) == (False, 1, -1)
    audit.observe(["|switch|p2a: Umbreon|Umbreon, L50|100/100"])
    assert audit.evidence(1, 0) is None


def test_skip_predictor_orders_channels_relative_to_current_room():
    rows = Examples(
        {},
        torch.tensor([[1.0, -1.0], [1.0, -1.0], [0.0, 0.0]]),
        torch.tensor([False, True, True]),
        torch.empty(3),
        torch.arange(3),
        3,
    )
    assert design(rows).tolist() == [[1.0, -1.0], [-1.0, 1.0], [0.0, 0.0]]
