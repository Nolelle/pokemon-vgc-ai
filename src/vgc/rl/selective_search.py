"""Refine a few legal rows of a completed public search by one more turn."""

from __future__ import annotations

import numpy as np

from vgc.rl import rust_search
from vgc.rl.replica_search import search_sampled_worlds


def shortlist_indices(probabilities, matrices, priors, strategies, weights, worst_weight):
    """Preserve possible sampled actions, then fill three rows by equilibrium score."""
    probs = np.asarray(probabilities)
    weights = np.asarray(weights) / sum(weights)
    scores = sum(
        w
        * (worst_weight * (m @ np.asarray(q)) + (1 - worst_weight) * (m @ (np.asarray(p) / sum(p))))
        for w, m, p, q in zip(weights, matrices, priors, strategies, strict=True)
    )
    best = int(np.argmax(probs))
    keep = [best]
    # Match select_search_action_index: only mix rows with at least 25% mass when
    # the largest probability is below 60%.
    if probs[best] < 0.6:
        keep.extend(int(i) for i in np.flatnonzero(probs >= 0.25) if i != best)
    keep.extend(int(i) for i in np.argsort(-scores, kind="stable") if i not in keep)
    return sorted(keep[:3])


def _leaf_values(policy, clones, roots):
    values = np.zeros(len(clones))
    pending = []
    for i, (clone, root) in enumerate(zip(clones, roots, strict=True)):
        if clone.over:
            if clone.winner is not None:
                values[i] = 1.0 if clone.winner == root.our_side_idx else -1.0
        else:
            pending.append(i)
    if pending:
        obs = np.stack([roots[i].encode_obs(clones[i], roots[i].our_side_idx) for i in pending])
        values[pending] = rust_search._batched_values_from_obs(policy, obs)
    if not np.isfinite(values).all() or (np.abs(values) > 1).any():
        raise ValueError("Invalid selective-search leaf value")
    return values


def refine_selective_blend(
    baseline,
    public,
    worlds,
    select,
    opp_priors,
    matrices,
    clones,
    roots,
    meta,
    policy,
    space,
    *,
    seeds,
    iterations,
    max_actions,
    max_opponent_actions=None,
    max_worlds,
    worst_case_weight,
    shallow_seconds,
    shallow_trimmed,
):
    """Reuse shallow public-world leaves, holding each world's replies and priors fixed.

    Return the completed shallow strategy whenever the optional extra turn cannot
    finish within the clock reserve. Each branch is the existing world simulation,
    including terminal outcomes and any Perish Song extension.
    """
    audit = {
        "applied": False,
        "reason": "deadline",
        "shallow_actions": list(baseline.actions),
        "shallow_probabilities": list(baseline.probabilities),
        "shallow_top_action": baseline.actions[int(np.argmax(baseline.probabilities))],
    }
    if shallow_trimmed:
        audit["reason"] = "shallow_budget_trimmed"
        return baseline, audit

    def has_time(reserve):
        remaining = rust_search.clock_time_left()
        return remaining is None or remaining > reserve

    reserve = rust_search._SOFT_DEADLINE_RESERVE_S
    # The extension typically covers three of eight full matrix rows and needs a
    # second solve. Allow half the measured shallow cost plus the ordinary reserve.
    if not has_time(reserve + 0.5 * shallow_seconds):
        return baseline, audit

    try:
        rust_search._check_cancelled()
        payoffs = [matrices[id(w.state)] for w in worlds]
        priors = [
            opp_priors(w.opponent_observation, cols)
            for w, cols in zip(worlds, baseline.opponent_actions, strict=True)
        ]
        rows = shortlist_indices(
            baseline.probabilities,
            payoffs,
            priors,
            baseline.opponent_probabilities,
            [w.weight for w in worlds],
            worst_case_weight,
        )
        selected = tuple(baseline.actions[i] for i in rows)
        audit["shortlist"] = list(selected)
        row_set = set(rows)
        subset_clones, subset_roots = [], []
        subset_meta = []
        for (wi, row, col), clone, root in zip(meta, clones, roots, strict=True):
            if row in row_set:
                if root is not worlds[wi].state:
                    raise ValueError("Selective search leaf world mismatch")
                subset_clones.append(clone)
                subset_roots.append(root)
                subset_meta.append((wi, row, col))
        expected_meta = [
            (wi, row, col)
            for wi, matrix in enumerate(payoffs)
            for row in rows
            for col in range(matrix.shape[1])
            for _ in range(seeds)
        ]
        if subset_meta != expected_meta:
            raise ValueError("Selective search leaf geometry mismatch")

        def cell_means(values):
            result = []
            offset = 0
            for matrix in payoffs:
                shape = (len(rows), matrix.shape[1], seeds)
                size = int(np.prod(shape))
                result.append(values[offset : offset + size].reshape(shape).mean(-1))
                offset += size
            if offset != len(values):
                raise ValueError("Selective search leaf geometry mismatch")
            return result

        shallow_cells = cell_means(_leaf_values(policy, subset_clones, subset_roots))
        if not has_time(reserve):
            return baseline, audit
        active = [i for i, clone in enumerate(subset_clones) if not clone.over]
        rust_search._batch_step_policy_rollout(
            [subset_clones[i] for i in active], [subset_roots[i] for i in active], policy, space
        )
        if not has_time(reserve):
            return baseline, audit
        deep_cells = cell_means(_leaf_values(policy, subset_clones, subset_roots))
        blended = {
            id(w.state): matrix[rows] + 0.5 * (deep - shallow)
            for w, matrix, deep, shallow in zip(
                worlds, payoffs, deep_cells, shallow_cells, strict=True
            )
        }
        replies_by_world = {
            id(w.state): replies
            for w, replies in zip(worlds, baseline.opponent_actions, strict=True)
        }

        def select_rows(obs):
            return selected if obs is public else select(obs)

        def evaluate(root, actions, replies):
            if actions != selected or replies != replies_by_world[id(root)]:
                raise ValueError("Selective search candidates changed")
            return blended[id(root)]

        if not has_time(reserve):
            return baseline, audit
        result = search_sampled_worlds(
            public,
            worlds,
            select_rows,
            evaluate,
            action_key=str,
            max_actions=max_actions,
            max_opponent_actions=max_opponent_actions,
            max_worlds=max_worlds,
            iterations=iterations,
            worst_case_weight=worst_case_weight,
            opponent_priors=opp_priors,
        )
        rust_search._check_cancelled()
        if not has_time(reserve):
            return baseline, audit
    except rust_search._SearchCancelled:
        return baseline, audit

    audit.update(applied=True, reason="complete")
    return result, audit
