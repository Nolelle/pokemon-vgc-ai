"""Opponent probability calibration changes only the public matrix solver."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vgc.rl import rust_search as search


@pytest.mark.parametrize("exponent,adaptive", [(0.1, False), (0.1, True), (1.0, True), (0.0, True)])
def test_calibration_and_adaptive_risk_reuse_original_matrix(exponent, adaptive):
    pytest.importorskip("pikapro")
    torch = pytest.importorskip("torch")
    from vgc.rl.env import DirectBattle
    from vgc.rl.replica_engine import ReplicaRustWorker
    from vgc.rl.rust_policy import RustFactoredPolicy

    team = (
        (Path(__file__).resolve().parents[1] / "teams/md_ladder_01.packed.txt").read_text().strip()
    )
    torch.manual_seed(19)
    model = RustFactoredPolicy(width=32, layers=1).eval()
    options = dict(worlds=3, actions=8, seeds=1, iterations=100, seed=31, record_replies=True)
    with ReplicaRustWorker() as worker:
        game = DirectBattle.start(worker, "calibration-test", team, team, seed=[1, 2, 3, 4])
        try:
            game.step({"p1": "team 1234", "p2": "team 1234"})
            view = game.battles["p1"]
            baseline, control = search.search_public_rust(view, team, model, **options)
            result, audit = search.search_public_rust(
                view, team, model, opponent_exponent=exponent, adaptive_risk=adaptive, **options
            )
            assert baseline.actions == result.actions
            assert baseline.opponent_actions == result.opponent_actions
            assert audit["original_actions"] == list(baseline.actions)
            assert audit["original_probabilities"] == list(baseline.probabilities)
            assert control["effective_worst_case_weight"] == 0.5
            assert audit["opponent_exponent"] == exponent
            assert audit["adaptive_risk"] is adaptive
            risks, weights = [], []
            for reference, world in zip(
                control["opponent_replies"], audit["opponent_replies"], strict=True
            ):
                assert world["selected"] == reference["selected"]
                assert world["raw_prior"] == reference["raw_prior"] == reference["applied_prior"]
                raw = np.asarray(world["raw_prior"])
                expected = raw**exponent
                expected /= expected.sum()
                np.testing.assert_allclose(world["applied_prior"], expected, atol=1e-14)
                risks.append(1.0 - expected.max())
                weights.append(world["weight"])
            expected_risk = np.average(risks, weights=weights) if adaptive else 0.5
            assert audit["effective_worst_case_weight"] == pytest.approx(expected_risk)
        finally:
            game.close()


def test_exponent_validation():
    for exponent in (-0.1, float("nan"), float("inf")):
        with pytest.raises(ValueError, match="opponent_exponent"):
            search.search_public_rust(SimpleNamespace(), "", None, opponent_exponent=exponent)
