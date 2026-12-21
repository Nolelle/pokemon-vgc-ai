import numpy as np

from offline.v5_switch_study import (
    active_members,
    fit_logistic,
    group_folds,
    metrics,
    predict_logistic,
    threshold,
)


def test_opponent_folds_keep_every_game_and_slot_together():
    groups = np.array(["alice", "bob", "alice", "carol", "dave", "eve", "bob"])
    folds = group_folds(groups, 5, seed=123)
    for k in range(5):
        assert set(groups[folds == k]).isdisjoint(groups[folds != k])
    assert np.array_equal(folds, group_folds(groups, 5, seed=123))


def test_active_forme_alias_resolved_from_dex():
    first = {"species_id": "floettemega", "base_species_id": "floette", "active": True}
    side = {"active_species": ["floetteeternal", None], "pokemon": [first]}
    assert active_members(side) == [first, None]


def test_logistic_calibration_and_threshold_use_held_out_scores():
    x = np.array([[-2.0], [-1.0], [0.0], [1.0], [2.0], [3.0]])
    y = np.array([0, 0, 0, 1, 1, 1])
    model = fit_logistic(x, y)
    p = predict_logistic(model, x)
    cutoff = threshold(y, p)
    assert np.all(np.diff(p) > 0)
    stats = metrics(y, p, p >= cutoff)
    assert stats["precision"] == stats["recall"] == 1.0
    assert 0 < stats["nll"] < 0.69
