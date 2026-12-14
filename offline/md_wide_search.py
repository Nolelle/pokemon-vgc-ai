"""Offline incremental rectangular search. The production solver is left untouched."""

from time import monotonic
from unittest.mock import patch
import numpy as np
import pikapro
from vgc.rl import rust_search as rs
from vgc.rl.replica_search import ReplicaSearchResult, _solve

if __package__:
    from . import md_search_variants as variants
    from .md_wide_engine import evaluate
else:
    import md_search_variants as variants
    from md_wide_engine import evaluate

_BASE_SEARCH = rs.search_public_rust


def ranked(root, side, policy, space, allowed, fetch):
    if root.battle.request_kind(side) == "wait":
        return {"<wait>": 1.0}
    obs = root.encode_obs(root.battle, side)
    mask, minimum, _ = rs._factored_mask_for_battle(root.battle, side, space, obs)
    pairs, p, _ = policy.top_joint_actions(obs, mask, minimum, space, limit=space.slot_size**2)
    ids = variants._legal_indices(root, side, obs, pairs, space, allowed)
    # Match the production normalization for the prior bonus on existing rows.
    norm = max(float(p[:fetch].sum()), 1e-12)
    scores = {wire: float(p[i]) / norm for wire, i in ids.items()}
    for wire in sorted(allowed):
        scores.setdefault(wire, 0.0)
    return scores


def expand(initial, scores, limit, plans=False):
    if not limit:
        return tuple(initial)
    keys = list(scores)
    if plans:
        initial_plans = set(map(variants.joint_plan, initial))
        reps, _ = variants._plan_representatives(
            list(map(variants.joint_plan, keys)), list(scores.values())
        )
        keys = [keys[i] for i in reps if variants.joint_plan(keys[i]) not in initial_plans] + keys
    return tuple(dict.fromkeys([*initial, *keys]))[: max(limit, len(initial))]


def solve(rows, cols, mats, weights, priors, risk, iterations):
    # Same regularization and shared-response rule as replica_search, without
    # coupling the number of rows to the number of columns.
    mixed = []
    for mat, c, prior in zip(mats, cols, priors, strict=True):
        p = np.array([max(prior.get(w, 0.0), 1e-9) for w in c])
        mixed.append(risk * mat + (1 - risk) * (mat @ (p / p.sum()))[:, None])
    if all(set(c) == set(cols[0]) for c in cols):
        perms = [[c.index(w) for w in cols[0]] for c in cols]
        merged = sum(w * m[:, perm] for w, m, perm in zip(weights, mixed, perms, strict=True))
        p, q, value, gap = _solve([merged], np.ones(1), iterations)
        qs = [q[0][np.argsort(perm)] for perm in perms]
    else:
        p, qs, value, gap = _solve(mixed, weights, iterations)
    return ReplicaSearchResult(
        rows,
        tuple(map(float, p)),
        float(np.clip(value, -1, 1)),
        tuple(tuple(map(float, q)) for q in qs),
        tuple(cols),
        gap,
    )


def threat_columns(roots, initial, priors, pick, limit, policy, space, seed, deadline):
    """Use paired one-turn screens to find untested responses to the solved baseline."""
    if not limit:
        return initial
    pools = []
    jobs = []
    for root, kept, prior in zip(roots, initial, priors, strict=True):
        if len(kept) >= limit or len(prior) <= len(kept) or "<wait>" in kept:
            pools.append(())
            continue
        # Include alternative targets after distinct plans. Compare against incumbent
        # replies under identical luck, so both sides of this screen use the same horizon.
        pool = expand(kept, prior, len(kept) + 2 * limit, True)
        pools.append(pool)
        jobs.extend((root, pick, c) for c in pool)
    vals = evaluate(jobs, policy, space, [seed], rollout_turns=0, deadline=deadline)
    out = []
    offset = 0
    for kept, pool in zip(initial, pools, strict=True):
        if not pool:
            out.append(kept)
            continue
        values = vals[offset : offset + len(pool)]
        offset += len(pool)
        threshold = min(values[: len(kept)])
        threats = [pool[i] for i in np.argsort(values, kind="stable") if values[i] < threshold]
        out.append((*kept, *threats[: limit - len(kept)]))
    return out


def search_wide(
    battle, team, policy, *, own_limit=8, opp_limit=12, budget=8.0, strategy="rank", **kwargs
):
    """Complete the incumbent first. Budget is a soft total in seconds, zero for offline unlimited."""
    if min(own_limit, opp_limit, budget) < 0 or strategy not in (
        "rank",
        "plans",
        "adaptive",
        "threat",
    ):
        raise ValueError("invalid width settings")
    if kwargs.get("hybrid_mcts") or kwargs.get("second_turn_branch", 1) != 1:
        raise ValueError("requires standard matrix search")
    start = monotonic()
    deadline = start + budget if budget else None
    baseline_solver = rs.search_sampled_worlds
    data = []

    def capture(obs, worlds, select, matrix, **settings):
        result = baseline_solver(obs, worlds, select, matrix, **settings)
        for world, cols in zip(worlds, result.opponent_actions, strict=True):
            data.append((world.state, world.weight, matrix(world.state, result.actions, cols)))
        return result

    with patch.object(rs, "search_sampled_worlds", capture):
        base, audit = _BASE_SEARCH(battle, team, policy, **kwargs)
    best = base
    original = base.actions[int(np.argmax(base.probabilities))]
    stages = []
    info = dict(
        timeout=False, stages=stages, new_pick=False, base_s=monotonic() - start, base_pick=original
    )
    audit["wide"] = info
    if not data or audit.get("budget_trimmed") or not (own_limit or opp_limit):
        return base, audit
    roots, weights, mats = zip(*data, strict=True)
    weights = np.asarray(weights, dtype=float)
    weights /= weights.sum()
    space = pikapro.ActionSpace("championsvgc")
    fetch = max(24, kwargs.get("actions", 8) * 3)
    common = set.intersection(
        *(
            {str(c) for c in r.battle.legal_choices(r.our_side_idx)}
            if r.battle.request_kind(r.our_side_idx) != "wait"
            else {"<wait>"}
            for r in roots
        )
    )
    if not set(base.actions) <= common:
        info["skipped"] = "no_common_rows"
        return base, audit
    own = ranked(roots[0], roots[0].our_side_idx, policy, space, common, fetch)
    priors = [
        ranked(
            r,
            r.opp_side_idx,
            policy,
            space,
            set(map(str, r.battle.legal_choices(r.opp_side_idx))),
            fetch,
        )
        for r in roots
    ]
    rows = expand(base.actions, own, own_limit)
    cols = [
        expand(c, p, opp_limit, strategy in ("plans", "adaptive"))
        for c, p in zip(base.opponent_actions, priors, strict=True)
    ]
    info.update(
        legal_own=len(own),
        legal_opp=[len(p) for p in priors],
        base_rows=len(base.actions),
        base_cols=[len(c) for c in base.opponent_actions],
    )
    rng = np.random.default_rng(kwargs.get("seed", 1))
    seeds = [tuple(map(int, rng.integers(0, 2**16, size=4))) for _ in range(kwargs.get("seeds", 4))]
    if strategy == "threat":
        screen_seed = tuple(map(int, rng.integers(0, 2**16, size=4)))
        try:
            cols = threat_columns(
                roots,
                base.opponent_actions,
                priors,
                original,
                opp_limit,
                policy,
                space,
                screen_seed,
                deadline,
            )
        except TimeoutError:
            info["timeout"] = True
            return base, audit
        info["screen_s"] = monotonic() - start - info["base_s"]
    bonus = kwargs.get("prior_bonus", 0.025)
    risk = kwargs.get("worst_case_weight", 0.5)

    def extra(wire):
        return bonus * float(np.log(max(own.get(wire, 0.0), 1e-4)))

    # The production solver has a separate damage tiebreak for uniformly lost
    # positions. Avoid combining that scale with expanded, prior-adjusted cells.
    if any(np.max(m) <= -0.90 and np.ptp(m) < 0.02 for m in mats):
        info["skipped"] = "flat_loss"
        return base, audit
    initial = kwargs.get("actions", 8)
    maximum = max(len(rows), max(map(len, cols)), initial)
    widths = sorted({initial, maximum, *(n for n in (12, 16, 24, 32, 48) if initial < n < maximum)})
    # Forecast the next complete rectangle from measured throughput, including
    # solver time. Keep the last complete solution when the next stage won't fit.
    per_cell = info["base_s"] / sum(m.size for m in mats)
    for n in widths:
        new_rows = rows[:n]
        new_cols = [c[:n] for c in cols]
        shapes = [(len(new_rows), len(c)) for c in new_cols]
        if all(m.shape == shape for m, shape in zip(mats, shapes, strict=True)):
            continue

        stage_start = monotonic()
        count = sum(a * b - m.size for (a, b), m in zip(shapes, mats, strict=True))
        if (
            strategy in ("adaptive", "threat")
            and deadline
            and stage_start + count * per_cell > deadline
        ):
            info["predicted_stop"] = n
            break

        def missing():
            for wi, (m, c) in enumerate(zip(mats, new_cols, strict=True)):
                for i in range(len(new_rows)):
                    for j in range(m.shape[1] if i < m.shape[0] else 0, len(c)):
                        yield wi, i, j

        jobs = ((roots[k], new_rows[i], new_cols[k][j]) for k, i, j in missing())
        try:
            vals = evaluate(
                jobs,
                policy,
                space,
                seeds,
                rollout_turns=kwargs.get("rollout_turns", 1),
                deadline=deadline,
            )
        except TimeoutError:
            info["timeout"] = True
            break
        expanded = [np.empty(shape) for shape in shapes]
        for old, new in zip(mats, expanded, strict=True):
            new[: old.shape[0], : old.shape[1]] = old
        for (k, i, j), v in zip(missing(), vals, strict=True):
            expanded[k][i, j] = v + extra(new_rows[i])
        if not all(np.isfinite(m).all() for m in expanded):
            raise ValueError("invalid scores")
        candidate = solve(
            new_rows, new_cols, expanded, weights, priors, risk, kwargs.get("iterations", 2000)
        )
        if deadline and monotonic() > deadline:
            info["timeout"] = True
            break
        per_cell = (monotonic() - stage_start) / count
        best = candidate
        mats = expanded
        pick = best.actions[int(np.argmax(best.probabilities))]
        info["new_pick"] = pick != original
        stages.append(
            dict(
                width=n,
                rows=len(new_rows),
                cols=[len(c) for c in new_cols],
                cells=len(vals),
                elapsed_s=monotonic() - start,
                pick=pick,
                added_row=pick not in base.actions,
                value=best.value,
                gap=best.exploitability,
            )
        )
    return best, audit
