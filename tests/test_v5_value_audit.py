import numpy as np
import pytest

from offline.v5_value_audit_report import analyze, weighted_auc


def test_weighted_auc_counts_wins_losses_and_ties_in_score():
    p = np.array([0.1, 0.8, 0.8])
    wins = np.array([0, 2, 1])
    losses = np.array([2, 0, 1])
    assert weighted_auc(p, wins, losses) == pytest.approx(5/6)


def test_calibrated_probabilities_score_better_than_cross_roster_rate():
    p = np.array([0., 1., 0., 1.])
    y = np.repeat(p[:, None], 4, axis=1)
    groups = [('a',), ('a',), ('b',), ('b',)]
    result = analyze(p, y, groups, bootstraps=20)
    metrics = result['metrics']
    for k in ('brier', 'bias', 'ece', 'squared_latent_error'):
        assert metrics[k]['value'] == 0
    assert metrics['brier_gain']['value'] == 0.25
    assert metrics['auc']['value'] == 1
    assert result['bins'][0]['roots'] == result['bins'][1]['roots'] == 2


def test_repeated_draws_include_the_half_point_for_ties():
    y = np.array([[0, 1, 0.5, 0.5], [0.5, 0.5, 0, 1]])
    result = analyze([0.5, 0.5], y, [('a',), ('b',)], bootstraps=20)
    assert result['metrics']['brier']['value'] == 0.125
    assert result['metrics']['squared_latent_error']['value'] == 0
    assert result['metrics']['auc']['value'] == 0.5
