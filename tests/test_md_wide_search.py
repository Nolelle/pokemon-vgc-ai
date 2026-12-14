"""An expanded solver must reproduce incumbent strategies at the same width."""

import numpy as np
import pytest
from vgc.rl.replica_search import SampledWorld, search_sampled_worlds
from offline.md_wide_search import solve, expand


@pytest.mark.parametrize("columns", [(("x", "y"), ("y", "x")), (("x", "y"), ("x", "z", "y"))])
def test_same_solver_at_equal_width(columns):
    rows = ("a", "b", "c")
    weights = np.array([0.3, 0.7])
    priors = [dict(x=0.7, y=0.3), dict(x=0.2, y=0.3, z=0.5)]
    rng = np.random.default_rng(31)
    mats = [rng.normal(size=(3, len(c))) for c in columns]
    expected = search_sampled_worlds(
        rows,
        [SampledWorld(i, i, w) for i, w in enumerate(weights)],
        lambda i: rows if i == rows else columns[i],
        lambda i, *_: mats[i],
        action_key=str,
        max_actions=8,
        max_worlds=2,
        iterations=200,
        opponent_priors=lambda i, c: [priors[i][a] for a in c],
    )
    result = solve(rows, columns, mats, weights, priors, 0.5, 200)
    assert (
        result.actions == expected.actions and result.opponent_actions == expected.opponent_actions
    )
    np.testing.assert_allclose(result.probabilities, expected.probabilities)
    for a, b in zip(result.opponent_probabilities, expected.opponent_probabilities, strict=True):
        np.testing.assert_allclose(a, b)
    assert result.exploitability == pytest.approx(expected.exploitability)


def test_expansion_preserves_incumbent_and_reaches_all_targets():
    initial = ("move 1 1, pass",)
    scores = {"move 1 2, pass": 0.6, "move 1 1, pass": 0.3, "switch 3, pass": 0.1}
    assert expand(initial, scores, 0) == initial
    assert expand(initial, scores, 2, True) == (*initial, "switch 3, pass")
    assert set(expand(initial, scores, 100, True)) == set(scores)


def test_threat_screen_preserves_base_and_only_adds_more_punishing_replies(monkeypatch):
    from offline import md_wide_search as wide

    keep = ("move 1, move 1", "move 2, move 2")
    priors = {keep[0]: 0.6, keep[1]: 0.3, "move 3, move 1": 0.07, "switch 4, move 1": 0.03}

    def evaluate(jobs, policy, space, seeds, **kwargs):
        assert [wire for _, _, wire in jobs] == list(priors)
        assert len(seeds) == 1
        return np.array([0.3, 0.1, 0.2, -0.1])

    monkeypatch.setattr(wide, "evaluate", evaluate)
    assert wide.threat_columns(
        [object()], [keep], [priors], "move 1", 4, None, None, (1, 2, 3, 4), None
    ) == [(*keep, "switch 4, move 1")]


def test_partial_expansion_never_replaces_a_completed_strategy(monkeypatch):
    from types import SimpleNamespace
    from offline import md_wide_search as wide

    class Battle:
        def legal_choices(self, side):
            return ["move 1", "move 2", "move 3"]

        def request_kind(self, side):
            return "move"

    root = SimpleNamespace(battle=Battle(), our_side_idx=0, opp_side_idx=1)

    def base(*args, **kw):
        result = wide.rs.search_sampled_worlds(
            None,
            [SampledWorld(root, None)],
            lambda _: ["move 1"],
            lambda *_: np.zeros((1, 1)),
            action_key=str,
            max_actions=1,
            max_worlds=1,
            iterations=10,
        )
        return result, {}

    monkeypatch.setattr(wide, "_BASE_SEARCH", base)
    monkeypatch.setattr(
        wide, "ranked", lambda *args: dict.fromkeys(root.battle.legal_choices(0), 1 / 3)
    )

    def interrupt(*args, **kwargs):
        raise TimeoutError

    monkeypatch.setattr(wide, "evaluate", interrupt)
    result, audit = wide.search_wide(None, None, None, actions=1, own_limit=3, opp_limit=3)
    assert audit["wide"]["timeout"] and not audit["wide"]["stages"]
    assert result.actions == ("move 1",) and result.opponent_actions == (("move 1",),)
