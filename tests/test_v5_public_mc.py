import numpy as np
import pytest

from offline.v5_public_mc import allocate, score_candidates, shortlist


def test_allocate_all_hypotheses_and_preserve_total():
    counts, w = allocate([0.7, 0.2, 0.1], 80)
    assert sum(counts) == 80
    assert min(counts) >= 4
    assert counts[0] > counts[1] > counts[2]
    np.testing.assert_allclose(w, [0.7, 0.2, 0.1])


def test_shortlist_preserves_raw_reference_and_admits_novel_common_action():
    choices = shortlist(
        "ref",
        "raw",
        {"a": 0.4, "ref": 0.3, "b": 0.2, "raw": 0.1},
        ["bad", "novel", "ref"],
        ["bad", "novel", "raw"],
        {"ref", "raw", "a", "b", "novel"},
    )
    assert choices == ["ref", "raw", "a", "novel"]


def test_score_uses_world_weights_and_paired_standard_error():
    p = np.array([[0, 1], [0, 1], [1, 0], [1, 0]])
    scores = score_candidates(p, [2, 2], [0.75, 0.25])
    assert scores["gain"] == pytest.approx([0, 0.5])
    assert scores["se"] == pytest.approx([0, 0])
    assert scores["mc_guarded"] == 1


def test_small_noisy_gain_is_rejected_by_guard():
    p = np.array([[0, 1], [1, 0], [0, 1], [1, 1]])
    scores = score_candidates(p, [4], [1])
    assert scores["mc_greedy"] == 1
    assert scores["mc_guarded"] == 0
