import numpy as np

from offline.v5_selective import shortlist_indices
from offline.v5_selective_report import summarize


def test_shortlist_preserves_two_live_mixture_actions_then_adds_best_other_row():
    p = [0.46, 0.45, 0.05, 0.04]
    mat = np.array([[0.1, 0.1], [0.2, 0.2], [0.8, 0.5], [0.3, 0.1]])
    assert shortlist_indices(p, [mat], [[1, 1]], [[0.5, 0.5]], [1], 0.5) == [0, 1, 2]


def test_shortlist_preserves_top_mass_even_when_equilibrium_values_disagree():
    p = [0.01, 0.01, 0.01, 0.97]
    mat = np.array([[0.9], [0.8], [0.7], [0.1]])
    assert shortlist_indices(p, [mat], [[1]], [[1]], [1], 0.5) == [0, 1, 3]


def test_timed_extension_retains_reference_when_extension_is_late():
    rows = []
    for roster in ("a", "b"):
        row = dict(
            roster=[roster], candidates=["ref", "deep"], terminal=[[0, 1], [0, 1]], choices={}
        )
        for arm in ("reference", "shortlist", "depth3", "blend3", "depth4"):
            row["choices"][arm] = {
                "choice": "ref" if arm == "reference" else "deep",
                "elapsed_seconds": 11 if arm == "depth4" else 1,
            }
        rows.append(row)
    report = summarize(rows)
    assert report["depth4"]["paired"]["gain"] == 1
    assert report["depth4"]["deadline"][10]["paired"]["gain"] == 0
    assert report["depth3"]["deadline"][10]["paired"]["gain"] == 1
