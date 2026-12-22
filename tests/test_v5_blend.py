"""Check blend scale, candidate boundary and outcome-independent decisions."""

from copy import deepcopy

import numpy as np

from offline.v5_blend import EQUAL, METHODS, decisions, fit_nonnegative, normalize, wire_inputs


def example():
    return dict(
        raw="raw",
        candidates=["raw", "a", "b", "wider-only"],
        searches=dict(
            incumbent=dict(
                mapped_actions=["a", None, "b"],
                probabilities=[0.7, 0, 0.3],
                choice="a",
                fallback=False,
                worlds=[dict(weight=1, matrix=[[0, 0], [1, 1], [1, -1]], priors=[3, 1])],
                values=dict(expected=[0, 1, 0.5], worst=[0, 1, -1], equilibrium=[0, 1, -0.2]),
            )
        ),
        terminal=[[1, 0, 0, 1], [0, 1, 0, 1]],
    )


def test_rank_scale_handles_ties_and_missing_scores():
    inputs = np.array([[1, 10, 5], [2, 10, 4], [2, 10, -np.inf]])
    expected = [[0, 0, 1], [1, 0, 0.5], [1, 0, 0]]
    np.testing.assert_array_equal(normalize(inputs), expected)
    np.testing.assert_array_equal(normalize(inputs * 3), expected)


def test_decision_uses_only_incumbent_candidates_and_public_data():
    row = example()
    model = dict(linear=np.zeros(7), weights=EQUAL)
    actions, x = wire_inputs(row, model["linear"])
    assert actions == ["a", "b", "raw"]
    assert x[2, METHODS.index("raw")] == 1
    assert np.isneginf(x[2, METHODS.index("expected")])
    choices = decisions(row, model)
    assert choices["expected"] == "b"
    assert "wider-only" not in choices.values()
    revised = deepcopy(row)
    revised["terminal"] = [[0, 0, 1, 1]]
    assert choices == decisions(revised, model)
    del revised["terminal"]
    assert choices == decisions(revised, model)


def test_nonnegative_weights_fit_independently_predictive_method():
    x = np.vstack([np.eye(len(METHODS)), -np.eye(len(METHODS))])
    weights = fit_nonnegative(x, x[:, METHODS.index("expected")])
    np.testing.assert_allclose(weights, np.eye(len(METHODS))[METHODS.index("expected")])
    np.testing.assert_array_equal(fit_nonnegative(x, np.zeros(len(x))), EQUAL)


def test_fallback_is_raw_even_when_scores_could_favor_other_candidate():
    row = example()
    row["searches"]["incumbent"].update(fallback=True, choice="raw")
    choices = decisions(row, dict(linear=np.ones(7), weights=EQUAL))
    assert set(choices.values()) == {"raw"}
