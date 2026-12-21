"""Public input isolation and within-position preference learning."""

from copy import deepcopy
import numpy as np
import torch

from offline.v5_rerank import decision, fit_ranker, loaded, predict, public_inputs, folds


def root():
    return dict(
        raw="a",
        candidates=["a", "b", "wider-only"],
        realized_turn=2,
        predictions={"slots": {}},
        terminal=[[0, 1, 1]],
        searches={
            "incumbent": dict(
                mapped_actions=["a", None, "b"],
                choice="a",
                fallback=False,
                probabilities=[0.7, 0, 0.3],
                worlds=[dict(weight=1, matrix=[[0, 0], [1, 1], [1, -1]], priors=[3, 1])],
                values=dict(expected=[0, 1, 0.5], equilibrium=[0, 1, -0.2], worst=[0, 1, -1]),
            )
        },
    )


def test_only_incumbent_public_matrices_enter_features():
    original = root()
    changed = deepcopy(original)
    changed["terminal"] = [[1, 0, 0]]
    changed["searches"]["wider"] = {"anything": 10000}
    changed["candidates"].append("unsearched")
    wires, x, c = public_inputs(original)
    assert wires == ["a", "b"]
    other, other_x, other_c = public_inputs(changed)
    assert other == wires
    np.testing.assert_array_equal(x, other_x)
    np.testing.assert_array_equal(c, other_c)
    assert x.shape == (2, 52)


def test_pairwise_models_learn_preference_within_each_position():
    torch.set_num_threads(1)
    x = np.zeros((2, 52))
    x[1, 0] = 1
    rows = [
        dict(
            actions=["a", "b"],
            x=x,
            context=np.zeros(13),
            incumbent="a",
            raw="a",
            y=np.array([[0, 1], [1, 1], [0, 1]]),
        )
        for _ in range(8)
    ]
    for name in ("rich_linear", "context_pairwise", "nonlinear_pairwise"):
        model = fit_ranker(rows, name)
        scores = predict(rows[0], model, loaded(model))
        assert decision(rows[0], scores, 0) == "b"
        assert decision(rows[0], scores, 100) == "a"


def test_roster_folds_are_stable_and_disjoint():
    rows = [dict(roster=(i,)) for i in range(12)]
    repeated = rows + rows[:4]
    assert folds(rows) == folds(repeated[::-1])
