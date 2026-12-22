"""Critical checks for joint opponent calibration and fixed-matrix reweighting."""

import numpy as np
import torch

from offline.v5_human import (
    FEATURES,
    adjusted_prior,
    fit,
    fold_map,
    predict_row,
    signature_features,
)


def example():
    sig = [
        [["move", "protect", 0, False], ["move", "blizzard", 0, False]],
        [["switch", "froslass"], ["move", "blizzard", 0, False]],
    ]
    priors = [0.99, 0.01]
    return sig, priors


def test_one_model_per_heldout_opponent():
    groups = ["x", "y", "z", "x", "a", "b", "c", "z"]
    mapping = fold_map(groups)
    assert mapping == fold_map(list(reversed(groups)))
    for fold in set(mapping.values()):
        assert {g for g in groups if mapping[g] == fold}.isdisjoint(
            g for g in groups if mapping[g] != fold
        )


def test_temperature_learns_overconfident_joint_probabilities():
    torch.set_num_threads(1)
    sig, prior = example()
    x = signature_features(sig, prior, {})
    rows = [
        dict(supported=True, worlds=[dict(x=x, label=np.array([i % 2 == 0, i % 2 == 1]), weight=1)])
        for i in range(10)
    ]
    coeff = fit(rows, "temperature")
    assert abs(coeff[0]) < 0.05
    assert np.all(coeff[1:] == 0)


def test_fixed_matrix_prior_invariance_and_legal_support():
    sig, prior = example()
    world = dict(
        fetched=["one", "two"],
        signatures=dict(zip(["one", "two"], sig, strict=True)),
        fetched_priors=prior,
        columns=["two", "one"],
        priors=[0.01, 0.99],
    )
    base = np.eye(1, len(FEATURES))[0]
    np.testing.assert_allclose(adjusted_prior(world, {}, base), [0.01, 0.99])
    np.testing.assert_allclose(adjusted_prior(world, {}, np.zeros(len(FEATURES))), [0.5, 0.5])
    world["columns"] = ["other", "one"]
    assert adjusted_prior(world, {}, base) == world["priors"]


def test_marginal_probability_uses_world_weights_and_partial_labels():
    sig, prior = example()
    row = dict(
        known=[0],
        components=[dict(kind="switch", id="froslass"), dict(kind="unknown")],
        worlds=[
            dict(
                x=signature_features(sig, prior, {}),
                signature=sig,
                selected=[sig[0]],
                label=np.array([False, True]),
                weight=0.7,
            ),
            dict(
                x=signature_features(sig, prior, {}),
                signature=sig,
                selected=[sig[1]],
                label=np.array([False, True]),
                weight=0.3,
            ),
        ],
    )
    res = predict_row(row, np.eye(1, len(FEATURES))[0], "incumbent")
    assert np.isclose(res["mass"], 0.01)
    assert res["coverage"]
    assert np.isclose(res["world_coverage"], 0.3)
