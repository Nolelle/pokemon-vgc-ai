"""Selective search reuses only legal public-world leaves and preserves its fallback."""

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pytest

from vgc.rl import rust_search
from vgc.rl.replica_search import SampledWorld, search_sampled_worlds
from vgc.rl.selective_search import refine_selective_blend, shortlist_indices


def test_shortlist_preserves_eligible_mixture_actions():
    payoffs = np.array([[0.1, 0.1], [0.2, 0.2], [0.8, 0.5], [0.3, 0.1]])
    assert shortlist_indices(
        [0.46, 0.45, 0.05, 0.04], [payoffs], [[1, 1]], [[0.5, 0.5]], [1], 0.5
    ) == [0, 1, 2]


@dataclass
class Leaf:
    value: float
    next_value: float
    over: bool = False
    winner: int | None = None


class Root:
    our_side_idx = 0

    def encode_obs(self, clone, side):
        assert side == self.our_side_idx
        return np.array([clone.value])


@pytest.mark.parametrize("deadline", ["none", "before", "after_rollout"])
def test_selective_blend_keeps_reply_columns_and_shallow_fallback(monkeypatch, deadline):
    our_actions = ("a", "b", "c", "d")
    public = object()
    worlds = [SampledWorld(Root(), 0, 0.6), SampledWorld(Root(), 1, 0.4)]
    replies = [("x", "y"), ("z",)]

    def select(obs):
        return our_actions if obs is public else replies[obs]

    priors = [[0.7, 0.3], [1.0]]

    def opp_priors(obs, actions):
        assert actions == replies[obs]
        return priors[obs]

    shallow = [
        np.array([[0.4, 0.3], [0.2, 0.1], [0.0, -0.2], [-0.6, -0.8]]),
        np.array([[0.4], [0.2], [0.0], [-0.5]]),
    ]
    deep = [
        np.array([[0.3, 0.0], [0.8, 0.7], [0.1, 0.0], [0.9, 0.8]]),
        np.array([[0.1], [0.8], [0.2], [0.9]]),
    ]
    bonuses = np.array([-0.02, -0.03, -0.05, -0.09])[:, None]
    matrices = {id(w.state): m + bonuses for w, m in zip(worlds, shallow, strict=True)}

    def solve(selector, values):
        return search_sampled_worlds(
            public,
            worlds,
            selector,
            values,
            action_key=str,
            iterations=100,
            opponent_priors=opp_priors,
        )

    baseline = solve(select, lambda root, *_: matrices[id(root)])
    rows = shortlist_indices(
        baseline.probabilities,
        list(matrices.values()),
        priors,
        baseline.opponent_probabilities,
        [0.6, 0.4],
        0.5,
    )
    assert rows == [0, 1, 2]
    expected_matrices = {
        id(world.state): ((a + b) * 0.5 + bonuses)[rows]
        for world, a, b in zip(worlds, shallow, deep, strict=True)
    }
    selected = tuple(our_actions[i] for i in rows)
    expected = solve(
        lambda obs: selected if obs is public else select(obs),
        lambda root, *_: expected_matrices[id(root)],
    )
    clones, roots, meta = [], [], []
    for w, (world, a, b) in enumerate(zip(worlds, shallow, deep, strict=True)):
        for i, j in np.ndindex(a.shape):
            for offset in (-0.05, 0.05):
                clones.append(Leaf(a[i, j] + offset, b[i, j] + offset))
                roots.append(world.state)
                meta.append((w, i, j))

    monkeypatch.setattr(rust_search, "_batched_values_from_obs", lambda _, obs: obs[:, 0])
    rolled = []

    def step(leaves, leaf_roots, policy, space):
        rolled.extend(leaves)
        for leaf in leaves:
            leaf.value = leaf.next_value

    monkeypatch.setattr(rust_search, "_batch_step_policy_rollout", step)
    monkeypatch.setattr(rust_search, "clock_cancelled", lambda: False)
    times = {"none": [None] * 5, "before": [1.0], "after_rollout": [10.0, 10.0, 1.0]}
    remaining = iter(times[deadline])
    monkeypatch.setattr(rust_search, "clock_time_left", lambda: next(remaining))

    result, audit = refine_selective_blend(
        baseline,
        public,
        worlds,
        select,
        opp_priors,
        matrices,
        clones,
        roots,
        meta,
        None,
        None,
        seeds=2,
        iterations=100,
        max_actions=8,
        max_worlds=2,
        worst_case_weight=0.5,
        shallow_seconds=1.0,
        shallow_trimmed=False,
    )
    if deadline == "none":
        assert audit["applied"] and audit["shortlist"] == list(selected)
        assert result.actions == expected.actions
        assert result.opponent_actions == expected.opponent_actions
        np.testing.assert_allclose(result.probabilities, expected.probabilities, atol=1e-15)
        assert result.value == pytest.approx(expected.value)
    else:
        assert not audit["applied"] and audit["reason"] == "deadline"
        assert result is baseline
    assert {id(c) for c in rolled} == (
        set()
        if deadline == "before"
        else {id(c) for c, (_, i, _) in zip(clones, meta) if i in rows}
    )
    for world, a in zip(worlds, shallow, strict=True):
        np.testing.assert_array_equal(matrices[id(world.state)], a + bonuses)


@pytest.mark.parametrize("retain_filter", [False, True])
def test_public_selective_mode_retains_shallow_result_on_deadline(monkeypatch, retain_filter):
    pytest.importorskip("pikapro")
    torch = pytest.importorskip("torch")
    from vgc.rl.env import DirectBattle
    from vgc.rl.replica_engine import ReplicaRustWorker
    from vgc.rl.rust_policy import RustFactoredPolicy

    team = (
        (Path(__file__).resolve().parents[1] / "teams/md_ladder_01.packed.txt").read_text().strip()
    )
    torch.manual_seed(23)
    policy = RustFactoredPolicy(width=32, layers=1).eval()
    with ReplicaRustWorker() as worker:
        game = DirectBattle.start(worker, "selective-deadline", team, team, seed=[1, 2, 3, 4])
        try:
            game.step({"p1": "team 1234", "p2": "team 1234"})
            battle = game.battles["p1"]
            sentinel = object()
            battle._vgc_direct_root = sentinel
            options = dict(worlds=2, actions=8, seeds=2, iterations=100, seed=42)
            baseline, _ = rust_search.search_public_rust(
                battle, team, policy, min_prior_prob=0.99 if retain_filter else 0.0, **options
            )
            shallow_complete = False

            def solve(*args, **kwargs):
                nonlocal shallow_complete
                result = search_sampled_worlds(*args, **kwargs)
                shallow_complete = True
                return result

            monkeypatch.setattr(rust_search, "search_sampled_worlds", solve)
            monkeypatch.setattr(
                rust_search, "clock_time_left", lambda: 1.0 if shallow_complete else 10.0
            )
            result, audit = rust_search.search_public_rust(
                battle,
                team,
                policy,
                selective_blend=True,
                min_prior_prob=0.99,
                retain_blend_filter=retain_filter,
                **options,
            )
            assert result == baseline
            assert audit["own_prior_cutoff"] == (0.99 if retain_filter else 0.0)
            assert not audit["selective_blend"]["applied"]
            assert audit["selective_blend"]["reason"] == "deadline"
            assert not audit["budget_trimmed"]
            assert battle._vgc_direct_root is sentinel
        finally:
            game.close()
