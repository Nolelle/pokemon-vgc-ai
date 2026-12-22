"""Extend only promising own rows of the existing public V5 search matrix."""

from __future__ import annotations

import argparse
from dataclasses import replace
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_midgame as mid
from offline.v52_continue import _check_fork
from offline.v5_scale import Budget, replay
from selfplay.v5_teacher import digest, json_digest, save_json
from selfplay.v5_teacher_data import map_search_result
from vgc.rl import rust_search as search
from vgc.rl.rust_search import select_search_action_index

SCREEN = Path("runs/v5_scale/screen")
ARMS = ("reference", "shortlist", "depth3", "blend3", "depth4")
SOURCES = [
    Path(__file__),
    Path(mid.__file__),
    Path(search.__file__),
    Path("src/vgc/rl/replica_search.py"),
    Path("offline/v5_midgame_continue.py"),
    Path("offline/v5_scale.py"),
    Path("src/vgc/rl/v5_live.py"),
]


def shortlist_indices(probabilities, matrices, priors, strategies, weights, worst_weight, count=3):
    """Include live solver-eligible choices, then best equilibrium row scores."""
    probs = np.asarray(probabilities)
    weights = np.asarray(weights) / sum(weights)
    score = sum(
        w
        * (worst_weight * (m @ np.asarray(q)) + (1 - worst_weight) * (m @ (np.asarray(p) / sum(p))))
        for w, m, p, q in zip(weights, matrices, priors, strategies, strict=True)
    )
    best = int(np.argmax(probs))
    keep = [best]
    if probs[best] < 0.6:
        keep.extend(int(i) for i in np.flatnonzero(probs >= 0.25) if i != best)
    keep.extend(int(i) for i in np.argsort(-score, kind="stable") if i not in keep)
    return sorted(keep[: min(count, len(probs))])


def terminal_value(clone, root):
    if clone.winner is None:
        return 0.0
    return 1.0 if clone.winner == root.our_side_idx else -1.0


def leaf_values(model, clones, roots):
    result = np.zeros(len(clones))
    pending = []
    for i, (clone, root) in enumerate(zip(clones, roots, strict=True)):
        if clone.over:
            result[i] = terminal_value(clone, root)
        else:
            pending.append(i)
    if pending:
        obs = np.stack([roots[i].encode_obs(clones[i], roots[i].our_side_idx) for i in pending])
        result[pending] = search._batched_values_from_obs(model, obs)
    if not np.isfinite(result).all() or (np.abs(result) > 1).any():
        raise ValueError("Malformed leaf value")
    return result


def deeper_step(model, clones, roots):
    # Match exactly the engine's production deterministic continuation decoder.
    active = [i for i, c in enumerate(clones) if not c.over]
    if active:
        search._batch_step_policy_rollout(
            [clones[i] for i in active], [roots[i] for i in active], model, clones[0].space
        )


def choose(result, audit, game, side, seed, raw):
    mapped = map_search_result(game, side, result, audit)
    if mapped is None:
        raise ValueError("Search mapping failed")
    rng = np.random.default_rng(seed)
    rng.integers(0, 2**31)  # Identical first draw consumed by PublicGame.search.
    actual = replace(result, actions=tuple(mapped), probabilities=tuple(mapped.values()))
    action = actual.actions[select_search_action_index(actual, rng)]
    if action not in {str(c) for c in game.battle.legal_choices(side)}:
        raise ValueError("Selected illegal action")
    return dict(
        choice=action,
        actions=list(result.actions),
        probabilities=list(result.probabilities),
        mapped=mapped,
        value=result.value,
        worlds=audit["searched"],
    )


@torch.no_grad()
def decisions(game, side, model, seed, raw):
    """Keep reference search unchanged; extend the same actual leaf objects after its solve."""
    original_resolve = search._batch_resolve_forced_switches
    original_solver = search.search_sampled_worlds
    captured, results, seconds = {}, {}, {}
    start = perf_counter()

    def capture(clones, turns, roots, policy, space):
        if not captured:
            captured.update(clones=list(clones), roots=list(roots))
        return original_resolve(clones, turns, roots, policy, space)

    def solve(public, worlds, select, evaluate, **kwargs):
        if results:
            raise ValueError("Unexpected extra production solver invocation")
        baseline = original_solver(public, worlds, select, evaluate, **kwargs)
        results["reference"] = baseline
        seconds["reference"] = perf_counter() - start
        matrices = [
            np.asarray(evaluate(w.state, baseline.actions, cols))
            for w, cols in zip(worlds, baseline.opponent_actions, strict=True)
        ]
        priors = [
            kwargs["opponent_priors"](w.opponent_observation, cols)
            for w, cols in zip(worlds, baseline.opponent_actions, strict=True)
        ]
        weights = [w.weight for w in worlds]
        rows = shortlist_indices(
            baseline.probabilities,
            matrices,
            priors,
            baseline.opponent_probabilities,
            weights,
            kwargs["worst_case_weight"],
        )
        selected = [baseline.actions[i] for i in rows]
        clone_list, root_list = captured["clones"], captured["roots"]
        # The initial cross-world batch is ordered world → own row → reply → four future draws.
        # Original production rollout mutates these very objects to its leaf states, including
        # the usual Perish Song extension. Keep terminal branches exact.
        index = 0
        subset_clones, subset_roots, shapes = [], [], []
        for w, mat in zip(worlds, matrices, strict=True):
            n, m = mat.shape
            block = np.arange(index, index + n * m * 4).reshape(n, m, 4)
            if any(root_list[i] is not w.state for i in block.ravel()):
                raise ValueError("Cross-world clone ordering drift")
            indices = block[rows].ravel()
            subset_clones.extend(clone_list[i] for i in indices)
            subset_roots.extend(root_list[i] for i in indices)
            shapes.append((len(rows), m, 4))
            index += n * m * 4
        if index != len(clone_list):
            raise ValueError("Reference clone count does not match four draws per cell")
        old = leaf_values(model, subset_clones, subset_roots)

        def cell_means(vals):
            ans = []
            offset = 0
            for shape in shapes:
                n = int(np.prod(shape))
                ans.append(vals[offset : offset + n].reshape(shape).mean(-1))
                offset += n
            if offset != len(vals):
                raise ValueError("Selective leaf geometry mismatch")
            return ans

        old_cells = cell_means(old)
        shallow = [m[rows].copy() for m in matrices]
        for original, measured in zip(shallow, old_cells, strict=True):
            bonus = original - measured
            # Production regularization (including the hopeless-position tiebreak) adds a
            # constant per own row. Reconstruct exactly up to batched float roundoff.
            np.testing.assert_allclose(bonus, np.broadcast_to(bonus[:, :1], bonus.shape), atol=5e-6)
        by_world = {id(w.state): i for i, w in enumerate(worlds)}
        post_selection = perf_counter()

        # All arms retain the exact opponent list and its prior, even after restricting our rows.
        def selector(obs):
            return selected if obs is public else select(obs)

        def solve_rows(name, payoffs, simulated_seconds):
            t = perf_counter()

            def values(root, actions, cols):
                i = by_world[id(root)]
                if tuple(actions) != tuple(selected) or tuple(cols) != baseline.opponent_actions[i]:
                    raise ValueError("Selective solver changed comparison candidates")
                return payoffs[i]

            result = original_solver(public, worlds, selector, values, **kwargs)
            results[name] = result
            seconds[name] = simulated_seconds + (perf_counter() - t)

        common_time = post_selection - start
        solve_rows("shortlist", shallow, common_time)
        deep_start = perf_counter()
        deeper_step(model, subset_clones, subset_roots)
        depth3 = cell_means(leaf_values(model, subset_clones, subset_roots))
        time3 = common_time + perf_counter() - deep_start
        delta3 = [after - before for after, before in zip(depth3, old_cells, strict=True)]
        matrix3 = [base + delta for base, delta in zip(shallow, delta3, strict=True)]
        blend3 = [base + 0.5 * delta for base, delta in zip(shallow, delta3, strict=True)]
        solve_rows("depth3", matrix3, time3)
        solve_rows("blend3", blend3, time3)
        deep_start = perf_counter()
        deeper_step(model, subset_clones, subset_roots)
        depth4 = cell_means(leaf_values(model, subset_clones, subset_roots))
        time4 = time3 + perf_counter() - deep_start
        matrix4 = [
            base + after - before
            for base, after, before in zip(shallow, depth4, old_cells, strict=True)
        ]
        solve_rows("depth4", matrix4, time4)
        captured.update(
            rows=rows,
            shortlist=selected,
            leaf_count=len(subset_clones),
            full_leaf_count=len(clone_list),
            shallow=shallow,
            extra1=matrix3,
            extra2=matrix4,
        )
        return baseline

    rng = np.random.default_rng(seed)
    with (
        patch.object(search, "_batch_resolve_forced_switches", capture),
        patch.object(search, "search_sampled_worlds", solve),
    ):
        reference, audit = game.search(side, model, rng)
    # Production clips the reported value after solving; the prior bonus can
    # otherwise put an entirely losing position below -1. The strategy is unchanged.
    results = {
        name: replace(result, value=float(np.clip(result.value, -1, 1)))
        for name, result in results.items()
    }
    if reference != results["reference"] or audit.get("budget_trimmed") or audit.get("cancelled"):
        raise ValueError("Reference altered or incomplete")
    choices = {
        name: dict(choose(result, audit, game, side, seed, raw), elapsed_seconds=seconds[name])
        for name, result in results.items()
    }
    if choices["reference"]["choice"] not in choices["shortlist"]["mapped"]:
        raise ValueError("Reference sampled choice excluded from shortlist")
    detail = dict(
        shortlist=captured["shortlist"],
        rows=captured["rows"],
        leaf_count=captured["leaf_count"],
        full_leaf_count=captured["full_leaf_count"],
        shallow=[m.tolist() for m in captured["shallow"]],
        depth3=[m.tolist() for m in captured["extra1"]],
        depth4=[m.tolist() for m in captured["extra2"]],
    )
    return choices, detail


def screen_roots(pool):
    rows, sources = [], {}
    for shard in range(4):
        path = SCREEN / str(shard) / "roots.json"
        data = json.loads(path.read_text())
        plan = data["plan"]
        if (
            plan["seed"] != 51260000
            or plan["model"] != mid.LADDER_SHA256
            or plan["pool"] != json_digest(pool)
            or plan["team"] != digest(mid.TEAM)
        ):
            raise ValueError("Source screen panel drift")
        sources[str(path)] = digest(path)
        for row in data["rows"]:
            # Alternate odd/even turn sets by opponent index; four positions per opponent in
            # source, two selected here, equal on each turn because each index appears once.
            if row["target_turn"] % 2 == row["opponent"] % 2:
                rows.append(row)
    if len(rows) != 96 or len({r["game_seed"] for r in rows}) != 96:
        raise ValueError("Screen selection is not 96 distinct positions")
    return rows, sources


@torch.no_grad()
def run(out, shard, shards, repeats, resume=False):
    torch.set_num_threads(1)
    mid.readiness()
    if digest(mid.CHECKPOINT) != mid.LADDER_SHA256:
        raise ValueError("Checkpoint changed")
    _, pool = mid.load_pools()
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    team = mid.TEAM.read_text().strip()
    all_rows, source = screen_roots(pool)
    rows, cases = [], []
    out.mkdir(parents=True, exist_ok=resume)
    plan = dict(
        shard=shard,
        shards=shards,
        repeats=repeats,
        terminal_seed=76260000 + shard,
        checkpoint=mid.LADDER_SHA256,
        team=digest(mid.TEAM),
        pool=json_digest(pool),
        sources={**source, **{str(p): digest(p) for p in SOURCES}},
        arms=ARMS,
        budget=dict(worlds=10, seeds=4, actions=8, rollout_turns=1, iterations=2000),
    )
    if resume:
        original = Path("runs/v5_selective/original_before_clamp.py")
        old_plan = json.loads((out / "plan.json").read_text())
        source = (
            str(Path(__file__).relative_to(Path.cwd()))
            if Path(__file__).is_absolute()
            else str(Path(__file__))
        )
        # Source key is the absolute module path when run via python -m.
        old_key = next(k for k in old_plan["sources"] if Path(k).name == Path(source).name)
        if digest(original) != old_plan["sources"][old_key]:
            raise ValueError("Original study source changed")
        if any(digest(k) != v for k, v in old_plan["sources"].items() if k != old_key):
            raise ValueError("Other original study inputs changed")
        if any(v != old_plan[k] for k, v in plan.items() if k not in ("sources", "arms")):
            raise ValueError("Resume plan drift")
        save_json(out / "initial_plan.json", old_plan)
        plan["sources"][str(original)] = digest(original)
        plan["source_transition"] = (
            "Production-equivalent clipping of result.value; preserved frozen earlier rows"
        )
    save_json(out / "plan.json", plan)
    with mid.ReplicaRustWorker() as worker:
        for i, old in enumerate(all_rows[shard::shards]):
            side = old["side"]
            game = replay(worker, old, pool, team)
            game.budget = Budget(10, 4)
            try:
                root = game.battle.fork()
                raw = mid.raw_first(game, side, model)
                if raw != old["raw"]:
                    raise ValueError("Raw policy drift")
                row_path = out / f"root{i:03}.json"
                if resume and row_path.exists():
                    prior = json.loads(row_path.read_text())
                    if (
                        prior["game_seed"] != old["game_seed"]
                        or prior["obs_sha256"] != old["obs_sha256"]
                    ):
                        raise ValueError("Saved pre-outcome root drift")
                    choices, detail = prior["choices"], prior["detail"]
                else:
                    choices, detail = decisions(game, side, model, old["search_seed"], raw)
                base = choices["reference"]
                want = old["searches"]["10x4"]
                if base["choice"] != want["choice"] or base["actions"] != want["candidate_actions"]:
                    raise ValueError("Reference action drift")
                np.testing.assert_array_equal(base["probabilities"], want["candidate_probs"])
                if base["worlds"] != want["worlds"]:
                    raise ValueError("Reference world count drift")
                _check_fork(root, game.battle)
                if sha256(game.observation(side)[0].tobytes()).hexdigest() != old["obs_sha256"]:
                    raise ValueError("Root observation changed")
                candidates = list(dict.fromkeys(choices[k]["choice"] for k in ARMS))
                if not set(candidates) <= {str(c) for c in root.legal_choices(side)}:
                    raise ValueError("Selected illegal candidate")
                row = {
                    k: old[k]
                    for k in (
                        "side",
                        "opponent",
                        "target_turn",
                        "realized_turn",
                        "game_seed",
                        "simulator_seed",
                        "obs_sha256",
                        "search_seed",
                        "roster",
                    )
                }
                row.update(choices=choices, detail=detail, candidates=candidates)
                rows.append(row)
                cases.append((root, side, candidates))
                if resume and row_path.exists():
                    if prior != row:
                        raise ValueError("Saved decisions changed on resume")
                else:
                    save_json(row_path, row)
                print(
                    i + 1,
                    len(all_rows[shard::shards]),
                    [
                        (k, round(c["elapsed_seconds"], 2), c["choice"] == base["choice"])
                        for k, c in choices.items()
                    ],
                    flush=True,
                )
            finally:
                game.close()
    save_json(out / "roots.json", dict(plan=plan, rows=rows))
    points, replies, seeds, draws, branches = mid.continue_cases(
        model, cases, repeats, plan["terminal_seed"], 32
    )
    for i, row in enumerate(rows):
        row.update(
            terminal=points[i].tolist(),
            replies=replies[i],
            seeds=seeds[i].tolist(),
            draws=draws[i].tolist(),
        )
    save_json(out / "results.json", dict(plan=plan, rows=rows, branches=branches))
    print("Complete", len(rows), branches, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--shards", type=int, default=1)
    p.add_argument("--repeats", type=int, default=24)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run(a.out, a.shard, a.shards, a.repeats, a.resume)
