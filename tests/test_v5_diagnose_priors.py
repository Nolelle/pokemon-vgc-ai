import numpy as np
import pytest

from offline.v5_diagnose_priors import priors
from offline.v5_diagnose_priors_report import known_labels, predict, probability_map, support


def test_solver_probability_floor_and_no_fetched_fallback():
    p = priors(["a", "b"], {"a": 0.2, "b": 1e-14})
    expected = np.array([0.2, 1e-9])
    np.testing.assert_array_equal(p, expected / expected.sum())
    assert priors(["a", "b"], {}) == [0.5, 0.5]
    with pytest.raises(ValueError, match="absent"):
        priors(["a", "b"], {"a": 0.3})


def test_joint_probability_aggregates_targets_and_hidden_worlds_before_scoring():
    a = (("move", "tailwind", False), ("switch", "rillaboom"))
    b = (("move", "protect", False), ("move", "protect", False))
    worlds = [
        dict(
            weight=1,
            identities=[a, a, b],
            probabilities=[0.2, 0.3, 0.5],
            legal_identities=[a, b],
            fetched_identities=[a, b],
        ),
        dict(
            weight=3,
            identities=[b],
            probabilities=[1.0],
            legal_identities=[a, b],
            fetched_identities=[b],
        ),
    ]
    components = [dict(kind="move", id="tailwind", mega=False), dict(kind="switch", id="rillaboom")]
    row = dict(tag="test", index=1, turn=1, worlds=worlds, components=components)
    distribution = probability_map(worlds, 1)
    assert distribution == {a: pytest.approx(0.125), b: pytest.approx(0.875)}
    result = predict(row, 1)
    assert result["nll"] == pytest.approx(-np.log(0.125))
    assert result["joint"]["brier"] == pytest.approx(2 * 0.875**2)
    assert result["slots"][1]["switch_prob"] == pytest.approx(0.125)
    assert result["support"]["legal_world_mass"] == 1.0
    assert result["support"]["fetched_world_mass"] == 0.25
    assert result["support"]["selected_world_mass"] == 0.25
    assert support(worlds, known_labels([components[0], {"kind": "unknown"}]))["selected"]


def test_missing_identity_has_full_loss_and_is_visible_as_coverage_failure():
    a = (("move", "tailwind", False), ("move", "protect", False))
    b = (("move", "protect", False), ("move", "protect", False))
    row = dict(
        tag="test",
        index=1,
        turn=1,
        worlds=[
            dict(
                weight=1,
                identities=[b],
                probabilities=[1.0],
                legal_identities=[a, b],
                fetched_identities=[a, b],
            )
        ],
        components=[dict(kind="move", id="tailwind", mega=False), {"kind": "unknown"}],
    )
    result = predict(row, 1)
    assert result["mass"] == 0
    assert result["support"]["fetched"] and not result["support"]["selected"]
    assert result["slots"][0]["brier"] == 2
    assert "joint" not in result
