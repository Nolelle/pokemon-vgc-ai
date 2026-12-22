"""Critical selection and training separation checks for the fresh scoring study."""

from copy import deepcopy

import numpy as np

from offline.v5_scoring import choose, fit, measure


def example(group):
    record = dict(
        mapped_actions=["a", None, "b"],
        probabilities=[0.7, 0, 0.3],
        choice="a",
        fallback=False,
        worlds=[dict(weight=1, matrix=[[0, 0], [1, 1], [1, -1]], priors=[3, 1])],
        values=dict(expected=[0, 1, 0.5], worst=[0, 1, -1], equilibrium=[0, 1, -0.2]),
    )
    return dict(
        roster=[group],
        raw="a",
        searches=dict(incumbent=record),
        candidates=["b", "a"],
        terminal=[[1, 0], [0.5, 0.5]],
    )


def test_held_out_roster_cannot_affect_its_weights():
    rows = [example("A"), example("B"), example("A")]
    revised = deepcopy(rows)
    for i in (0, 2):
        revised[i]["terminal"] = [[0, 1], [0, 1]]
    original, changed = fit(rows), fit(revised)
    np.testing.assert_array_equal(original[("A",)], changed[("A",)])
    assert not np.allclose(original[("B",)], changed[("B",)])


def test_unmapped_best_row_excluded_and_outcomes_matched_by_wire():
    rows = [example("A"), example("B")]
    r = rows[0]["searches"]["incumbent"]
    choices = choose(r, "a", np.zeros(7))
    assert choices["expected"] == "b"
    assert choices["equilibrium"] == choices["deterministic"] == "a"
    results = measure(rows, [choices, choices])
    assert results["expected"]["vs_incumbent"]["gain"] == 0.5
    assert np.isclose(results["distribution"]["score"], 0.4)
