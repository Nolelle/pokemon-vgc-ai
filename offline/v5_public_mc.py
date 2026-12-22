"""Paired stochastic terminal rollouts from public V5 search hypotheses."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_midgame as mid
from offline.arena_v51 import _ChoiceRequest, _joint_choices
from offline.v52_continue import _check_fork
from offline.v5_scale import Budget, replay
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM
from selfplay.distill_search_rust import _build_legal_signature_index, _choice_signature
from selfplay.order_rollouts import _forced_pairs
from selfplay.v5_teacher import digest, json_digest, save_json
from selfplay.v5_teacher_data import map_search_result
from vgc.rl import rust_search as search
from vgc.rl.rust_search import select_search_action_index

SOURCE = Path("runs/v5_width/confirm63260000")
ARMS = ("reference", "mc_guarded", "mc_greedy")
MAX_REQUESTS = 1000
SOURCES = [
    Path(__file__),
    Path(mid.__file__),
    Path(search.__file__),
    Path("src/vgc/rl/v5_live.py"),
    Path("src/vgc/rl/replica_search.py"),
    Path("offline/v5_scale.py"),
    Path("offline/arena_v51.py"),
    Path("selfplay/order_rollouts.py"),
    Path("offline/v5_midgame_continue.py"),
]


class Deadline(Exception):
    """No complete paired rollout batch before the decision deadline."""


class InvalidRollout(Exception):
    """A hypothetical position could not be represented by the policy decoder."""


def check_time(deadline):
    if deadline is not None and perf_counter() >= deadline:
        raise Deadline


def allocate(weights, groups, minimum=4):
    """Preserve every hypothesis; spend remaining draws by its prior weight."""
    w = np.asarray(weights, float)
    if not np.isfinite(w).all() or (w <= 0).any() or groups < minimum * len(w):
        raise ValueError("Invalid world weights or draw budget")
    w = w / w.sum()
    ideal = w * (groups - minimum * len(w))
    result = minimum + np.floor(ideal).astype(int)
    for i in np.argsort(-(ideal - np.floor(ideal)), kind="stable")[: groups - result.sum()]:
        result[int(i)] += 1
    return result.tolist(), w


def shortlist(ref, raw, base, full, ranked, eligible, limit=4):
    """Preserve the incumbent, consider raw and a newly admitted policy action."""
    # The solved full8 choice and its solver probabilities never participate.
    order = sorted(base, key=lambda k: -base[k])
    novel = [c for c in ranked if c in full and c not in base and c in eligible]
    choices = []

    def add(c):
        if c is not None and c in eligible and c not in choices and len(choices) < limit:
            choices.append(c)

    add(ref)
    if choices != [ref]:
        raise ValueError("Reference is not common to public hypotheses")
    add(raw)
    add(next((c for c in order if c not in choices and c in eligible), None))
    add(next((c for c in novel if c not in choices), None))
    for c in [*order, *ranked]:
        if c in base or c in full:
            add(c)
    return choices


def rank_and_map(model, worlds, game, side, base, full, raw, reference):
    # Reading the real own-seat request only is permitted. No opponent request or
    # rich observation of the true opponent enters candidate construction.
    own_legal, own_moves, own_species = _build_legal_signature_index(game.battle, side)
    allowed = list(dict.fromkeys([reference, raw, *base, *full]))
    signatures = {c: _choice_signature(c, own_moves, own_species) for c in allowed}
    if not set(signatures.values()) <= set(own_legal):
        raise ValueError("Stored own candidate not in real own request")
    mappings = []
    for w in worlds:
        root = w.state
        if root.battle is game.battle:
            raise ValueError("True simulator accidentally entered public search")
        legal, _, _ = _build_legal_signature_index(root.battle, root.our_side_idx)
        mappings.append({c: str(legal[sig]) for c, sig in signatures.items() if sig in legal})
    eligible = set.intersection(*(set(m) for m in mappings))
    root = worlds[0].state
    seat = root.our_side_idx
    obs = root.encode_obs(root.battle, seat)
    space = root.battle.space
    mask, ms, mapping = search._factored_mask_for_battle(root.battle, seat, space, obs)
    pairs, probs, _ = model.top_joint_actions(obs, mask, ms, space, limit=24)
    moves, species = search._extract_rust_request_meta(root.battle.request(seat))
    ranked = []
    for pair, prob in zip(pairs, probs, strict=True):
        wire = search._choice_str_from_slots(*pair, space, mapping)
        sig = _choice_signature(wire, moves, species)
        if sig in own_legal:
            actual = str(own_legal[sig])
            if actual not in ranked:
                ranked.append(actual)
    candidates = shortlist(reference, raw, base, full, ranked, eligible)
    # Incumbent/raw are allowed independently; every added candidate from an
    # unfiltered list must actually occur in the current public neural shortlist.
    if any(c not in base and c != raw and c not in ranked for c in candidates):
        raise ValueError("Novel shortlist candidate absent from live public ranking")
    return (
        candidates,
        [{c: m[c] for c in candidates} for m in mappings],
        dict(
            proposed=len(allowed),
            common=len(eligible),
            excluded=[c for c in allowed if c not in eligible],
            full8_ranked=sum(c in ranked for c in full),
            full8_total=len(full),
            novel_in_shortlist=sum(c not in base for c in candidates),
            ranked=ranked,
        ),
    )


def public_request(index, root, clone, side, draw):
    obs = root.encode_obs(clone, side)
    if not np.isfinite(obs).all():
        raise InvalidRollout("Nonfinite hypothesis observation")
    mask, minimum, mapping = search._factored_mask_for_battle(clone, side, clone.space, obs)
    forced = None
    if clone.request_kind(side) == "force_switch":
        try:
            forced = _forced_pairs(clone, side, clone.space, mask, mapping)
        except ValueError as e:
            raise InvalidRollout("Unrepresentable hypothetical forced switch") from e
        mask[: clone.space.slot_size] = False
        mask[list(forced)] = True
    return _ChoiceRequest(index, side, obs, mask, minimum, mapping, forced, torch.from_numpy(draw))


def sample_choices(model, jobs, space):
    if not jobs:
        return []
    try:
        return _joint_choices(model, jobs, space)
    except (ValueError, IndexError) as e:
        raise InvalidRollout("Hypothetical policy action could not be sampled") from e


@torch.no_grad()
def rollouts(model, worlds, weights, counts, mappings, candidates, seed, deadline):
    """Evaluate identical candidate sets on paired random streams in each hypothesis."""
    rng = np.random.default_rng(seed)
    groups = [wi for wi, count in enumerate(counts) for _ in range(count)]
    sim_seeds = rng.integers(1, 65536, (len(groups), 4))
    action_seeds = rng.integers(0, 2**63, len(groups))
    streams = [np.random.default_rng(int(s)).random((2, MAX_REQUESTS + 1, 2)) for s in action_seeds]
    jobs = []
    for g, wi in enumerate(groups):
        root = worlds[wi].state
        opp = root.opp_side_idx
        if root.battle.request_kind(opp) != "wait":
            jobs.append(public_request(g, root, root.battle, opp, streams[g][opp, 0]))
    space = worlds[0].state.battle.space
    replies = {g: wire for g, _, wire in sample_choices(model, jobs, space)}
    branches = []
    branch_groups = []
    branch_roots = []
    for g, wi in enumerate(groups):
        root = worlds[wi].state
        for c in candidates:
            clone = root.battle.fork(seed=sim_seeds[g].tolist())
            choices = {root.our_side_idx: mappings[wi][c]}
            if g in replies:
                choices[root.opp_side_idx] = replies[g]
            for seat, wire in sorted(choices.items()):
                if wire not in {str(x) for x in clone.legal_choices(seat)}:
                    raise InvalidRollout("Illegal mapped root or sampled reply")
                clone.submit(seat, wire)
            branches.append(clone)
            branch_groups.append(g)
            branch_roots.append(root)
    requests = np.ones((len(branches), 2), dtype=int)
    for _ in range(MAX_REQUESTS):
        check_time(deadline)
        jobs = []
        for i, (clone, root, g) in enumerate(
            zip(branches, branch_roots, branch_groups, strict=True)
        ):
            if clone.over:
                continue
            for seat in (0, 1):
                if clone.request_kind(seat) == "wait":
                    continue
                count = requests[i, seat]
                if count > MAX_REQUESTS:
                    raise InvalidRollout("Request limit exceeded")
                jobs.append(public_request(i, root, clone, seat, streams[g][seat, count]))
                requests[i, seat] += 1
        if not jobs:
            break
        for i, seat, wire in sample_choices(model, jobs, space):
            clone = branches[i]
            if wire not in {str(x) for x in clone.legal_choices(seat)}:
                raise InvalidRollout("Illegal hypothetical continuation choice")
            clone.submit(seat, wire)
    check_time(deadline)
    if not all(c.over for c in branches):
        raise InvalidRollout("Nonterminal hypothetical rollout")
    points = np.array(
        [
            0.5 if c.winner is None else float(c.winner == r.our_side_idx)
            for c, r in zip(branches, branch_roots, strict=True)
        ]
    ).reshape(len(groups), len(candidates))
    return points, dict(
        groups=groups,
        simulator_seeds=sim_seeds.tolist(),
        action_seeds=action_seeds.tolist(),
        opponent_replies=[replies.get(g) for g in range(len(groups))],
        requests=int(requests.sum() - 2 * len(branches)),
        world_weights=weights.tolist(),
    )


def score_candidates(points, counts, weights):
    """Measure weighted paired gain and within-hypothesis Monte Carlo standard error."""
    p = np.asarray(points, float)
    w = np.asarray(weights, float)
    if p.ndim != 2 or p.shape[0] != sum(counts) or len(counts) != len(w) or min(counts) < 2:
        raise ValueError("Incomplete paired data")
    if not np.isin(p, [0, 0.5, 1]).all() or not np.isclose(w.sum(), 1):
        raise ValueError("Malformed Monte Carlo outcomes")
    avg = np.zeros(p.shape[1])
    variance = np.zeros_like(avg)
    offset = 0
    for n, weight in zip(counts, w, strict=True):
        block = p[offset : offset + n]
        delta = block - block[:, [0]]
        avg += weight * block.mean(0)
        variance += weight**2 * delta.var(0, ddof=1) / n
        offset += n
    gain = avg - avg[0]
    se = np.sqrt(variance)
    guarded = gain - 1.28 * se
    return dict(
        scores=avg.tolist(),
        gain=gain.tolist(),
        se=se.tolist(),
        guarded=guarded.tolist(),
        mc_guarded=int(np.argmax(guarded)),
        mc_greedy=int(np.argmax(gain)),
    )


@torch.no_grad()
def decide(game, side, model, old, groups, budget=10):
    start = perf_counter()
    deadline = None if budget is None else start + budget
    captured = []
    original = search.search_sampled_worlds

    def intercept(public, worlds, select, evaluate, **kwargs):
        result = original(public, worlds, select, evaluate, **kwargs)
        if captured:
            raise ValueError("Unexpected second baseline solve")
        captured.extend(worlds)
        return result

    rng = np.random.default_rng(old["search_seed"])
    with patch.object(search, "search_sampled_worlds", intercept):
        result, audit = game.search(side, model, rng)
    mapped = map_search_result(game, side, result, audit)
    if mapped is None or not captured:
        raise ValueError("Incomplete baseline search")
    from dataclasses import replace

    actual = replace(result, actions=tuple(mapped), probabilities=tuple(mapped.values()))
    reference = actual.actions[select_search_action_index(actual, rng)]
    base_time = perf_counter() - start
    saved = old["searches"]["10x4"]
    if (
        reference != saved["choice"]
        or list(result.actions) != saved["candidate_actions"]
        or len(captured) != saved["worlds"]
    ):
        raise ValueError("Baseline replay mismatch")
    np.testing.assert_array_equal(result.probabilities, saved["candidate_probs"])
    candidates, mappings, coverage = rank_and_map(
        model,
        captured,
        game,
        side,
        mapped,
        list(old["searches"]["full8"]["mapped"]),
        old["raw"],
        reference,
    )
    weights = [w.weight for w in captured]
    counts, weights = allocate(weights, groups)
    records = dict(reference=reference, mc_guarded=reference, mc_greedy=reference)
    detail = dict(
        candidates=candidates,
        mappings=mappings,
        coverage=coverage,
        counts=counts,
        worlds=len(captured),
        weight=weights.tolist(),
        base_seconds=base_time,
        search_seed=old["search_seed"],
        mc_seed=int(old["search_seed"]) + 74111619,
        baseline_probs=list(result.probabilities),
        baseline_actions=list(result.actions),
    )
    if len(candidates) == 1:
        detail.update(
            finished=True, reason="single_common_action", seconds=perf_counter() - start, branches=0
        )
        return records, detail
    try:
        check_time(deadline)
        values, streams = rollouts(
            model, captured, weights, counts, mappings, candidates, detail["mc_seed"], deadline
        )
    except (Deadline, InvalidRollout) as exc:
        detail.update(
            finished=False,
            reason="deadline" if isinstance(exc, Deadline) else str(exc),
            seconds=perf_counter() - start,
            branches=0,
        )
        return records, detail
    scores = score_candidates(values, counts, weights)
    for arm in ("mc_guarded", "mc_greedy"):
        records[arm] = candidates[scores[arm]]
    elapsed = perf_counter() - start
    detail.update(
        finished=True,
        reason="complete",
        seconds=elapsed,
        branches=values.size,
        points=values.tolist(),
        score=scores,
        streams=streams,
    )
    if deadline is not None and elapsed > budget:
        detail["finished"] = False
        detail["reason"] = "deadline_after_score"
        records.update(mc_guarded=reference, mc_greedy=reference)
    return records, detail


def roots(pool):
    rows, sources = [], {}
    for shard in range(4):
        path = SOURCE / str(shard) / "roots.json"
        data = json.loads(path.read_text())
        plan = data["plan"]
        if (
            plan["seed"] != 63260000
            or plan["shard"] != shard
            or plan["model"] != LADDER_SHA256
            or plan["team"] != digest(TEAM)
            or plan["pool"] != json_digest(pool)
        ):
            raise ValueError("Source panel changed")
        sources[str(path)] = digest(path)
        for row in data["rows"]:
            if not {"10x4", "full8"} <= row["searches"].keys():
                raise ValueError("Missing public candidate lists")
            rows.append(row)
    if len(rows) != 192 or len({r["game_seed"] for r in rows}) != 192:
        raise ValueError("Expected 192 distinct roots")
    if Counter(r["target_turn"] for r in rows) != dict.fromkeys((2, 3, 4, 5), 48):
        raise ValueError("Turn schedule drift")
    return rows, sources


@torch.no_grad()
def run(out, shard, shards, groups, pilot=False, resume=False):
    torch.set_num_threads(1)
    mid.readiness()
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError("Checkpoint changed")
    model = mid.load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)
    _, pool = mid.load_pools()
    team = TEAM.read_text().strip()
    schedule, source = roots(pool)
    schedule = schedule[shard::shards]
    if pilot:
        # Spread four timing-only roots across all target turns. No terminal labels.
        schedule = [next(r for r in schedule if r["target_turn"] == t) for t in (2, 3, 4, 5)]
    out.mkdir(parents=True, exist_ok=resume)
    plan = dict(
        shard=shard,
        shards=shards,
        groups=groups,
        pilot=pilot,
        repeats=48,
        terminal_seed=83260000 + shard,
        checkpoint=LADDER_SHA256,
        team=digest(TEAM),
        pool=json_digest(pool),
        arms=list(ARMS),
        budget=10,
        sources={**source, **{str(p): digest(p) for p in SOURCES}},
        schedule=[r["game_seed"] for r in schedule],
    )
    if resume and json.loads((out / "plan.json").read_text()) != plan:
        raise ValueError("Resume source drift")
    save_json(out / "plan.json", plan)
    rows, cases = [], []
    with mid.ReplicaRustWorker() as worker:
        for i, old in enumerate(schedule):
            side = old["side"]
            game = replay(worker, old, pool, team)
            game.budget = Budget(10, 4)
            try:
                root = game.battle.fork()
                if mid.raw_first(game, side, model) != old["raw"]:
                    raise ValueError("Raw policy drift")
                file = out / f"root{i:03}.json"
                if resume and file.exists():
                    saved = json.loads(file.read_text())
                    if (
                        saved["game_seed"] != old["game_seed"]
                        or saved["obs_sha256"] != old["obs_sha256"]
                    ):
                        raise ValueError("Saved position drift")
                    choices, detail = saved["choices"], saved["detail"]
                else:
                    choices, detail = decide(game, side, model, old, groups, None if pilot else 10)
                _check_fork(root, game.battle)
                if sha256(game.observation(side)[0].tobytes()).hexdigest() != old["obs_sha256"]:
                    raise ValueError("True observation changed")
                if choices["reference"] != old["searches"]["10x4"]["choice"]:
                    raise ValueError("Reference drift")
                candidates = list(dict.fromkeys(choices[a] for a in ARMS))
                if not set(candidates) <= {str(c) for c in root.legal_choices(side)}:
                    raise ValueError("Illegal actual candidate")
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
                if resume and file.exists():
                    if row != saved:
                        raise ValueError("Frozen choice changed")
                else:
                    save_json(file, row)
                rows.append(row)
                cases.append((root, side, candidates))
                print(
                    i + 1,
                    len(schedule),
                    round(detail["base_seconds"], 2),
                    round(detail["seconds"], 2),
                    detail["reason"],
                    len(detail["candidates"]),
                    detail["branches"],
                    [choices[a] != choices["reference"] for a in ARMS],
                    flush=True,
                )
            finally:
                game.close()
    save_json(out / "roots.json", dict(plan=plan, rows=rows))
    if pilot:
        return
    points, replies, seeds, draws, branches = mid.continue_cases(
        model, cases, 48, plan["terminal_seed"], 32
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
    p.add_argument("--shards", type=int, default=2)
    p.add_argument("--groups", type=int, default=80)
    p.add_argument("--pilot", action="store_true")
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    run(a.out, a.shard, a.shards, a.groups, a.pilot, a.resume)
