import pytest

from offline.v5_adaptive import route
from offline.v5_clock_trial import historical
from vgc.clock import ClockState, budget_seconds
from vgc.models import PolicyConfig


def test_keep_last_complete_decision():
    row = dict(
        raw="a",
        searches={
            "10x4": dict(choice="b", confidence=0.8, elapsed_seconds=3),
            "16x8": dict(choice="c", elapsed_seconds=8),
        },
    )
    rule = "10x4/16x8/0.9"
    assert route(row, rule, 2) == ("a", 2, "raw")
    assert route(row, rule, 10) == ("b", 10, "retained")
    assert route(row, rule, 11) == ("c", 11, "expanded")
    assert route(row, "10x4/16x8/0.6", 10) == ("b", 3, "first")


def test_budget_boundary_and_tick_reserve():
    cfg = PolicyConfig()
    state = ClockState(380, 55)
    assert historical(state, "normal", cfg, now=0.001).fallback_only
    assert budget_seconds(state, "normal", cfg, 0.001).seconds == pytest.approx(9.99996)
    for bank in range(130, 421):
        for kind in ("normal", "critical", "forced_switch"):
            b = budget_seconds(ClockState(bank, 55), kind, cfg, 0)
            assert 25 * (b.seconds + 5) + 5 <= bank + 1e-9
    assert budget_seconds(ClockState(420, 5), "normal", cfg, 0).fallback_only
    assert budget_seconds(ClockState(140, 55), "critical", cfg, 0).fallback_only
