"""Critical value-audit invariants: no late labels, game weighting, tied scores."""

import numpy as np
import pytest

from offline import v5_diagnose_value as audit
from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.rust_policy import RICH_MON_WIDTH


def test_public_hp_is_unknown_bench_safe():
    obs = np.zeros(CONTEXT_OBS_SIZE, dtype=np.float32)
    mons = obs[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    mons[:4, 14] = 1
    mons[:4, 15] = 1
    mons[6:8, 12] = 1
    mons[6, 15] = 0.5
    mons[7, 15] = 0
    # Two unseen opponents contribute full HP regardless of their preview rows.
    assert audit.public_hp_prediction(obs) == pytest.approx(4 / 6.5)
    mons[8:, 15] = 0.01
    assert audit.public_hp_prediction(obs) == pytest.approx(4 / 6.5)


def test_game_balanced_scores_and_rank_ties():
    def row(game, outcome, prediction):
        return dict(
            game=game,
            cluster=game,
            prediction=prediction,
            outcome=outcome,
            public_hp_prediction=None,
        )

    rows = [row("win", 1, 0.7)] * 10 + [row("loss", 0, 0.2)]
    result = audit.analyze(rows, bootstrap=False)
    assert result["raw"]["outcome"] == pytest.approx(0.5)
    assert result["raw"]["brier"] == pytest.approx((0.3**2 + 0.2**2) / 2)
    assert result["turn_weighted"]["outcome"] == pytest.approx(10 / 11)
    assert result["raw"]["auc"] == 1
    assert audit.auc(np.array([0.5, 0.5]), np.array([1, 0]), np.ones(2)) == 0.5


def test_first_regular_request_and_terminal_distance():
    rows = [
        {"phase": phase, "turn": turn}
        for phase, turn in [
            ("move", 1),
            ("move", 1),
            ("forced_switch", 1),
            ("move", 2),
            ("move", 3),
        ]
    ]
    audit.annotate_turns(rows)
    assert [r["first_at_turn"] for r in rows] == [True, False, False, True, True]
    assert [r["regular_requests_after"] for r in rows] == [2, None, None, 1, 0]
