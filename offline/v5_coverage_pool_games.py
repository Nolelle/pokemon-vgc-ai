"""Matched ladder-team games against multiple opponent policies on ranked-preview rosters."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import asdict
import fcntl
import json
import math
from pathlib import Path
import time
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_full_game as base
from offline import v5_coverage_pool as pool
from offline.arena_v51 import _ChoiceRequest, _joint_choices
from selfplay.v5_teacher import digest, json_digest, load_parent, save_json
from vgc.clock import budget_seconds, STARTING_BANK_S
from vgc.rl.rust_search import _extract_rust_request_meta, _reply_signature, search_public_rust
from offline.v5_transfer_audit import base_species

STYLES = ("original_search", "greedy_v5", "sampled_v5")
SEED = 19261220


def schedule(rows, pairs, seed):
    """Systematic probability-proportional-to-frequency draw, balanced styles and seats."""
    rng = np.random.default_rng(seed)
    freq = np.array([row["frequency"] for row in rows])
    # Each empirical roster's allocated count differs from its exact quota by under one.
    draw = (np.arange(pairs) + rng.random()) * freq.sum() / pairs
    opponents = np.searchsorted(freq.cumsum(), draw, side="right")
    # Cycling styles among adjacent repeats protects common rosters from style concentration.
    style_order = rng.permutation(len(STYLES))
    styles = [STYLES[style_order[i % len(STYLES)]] for i in range(pairs)]
    seats = rng.permutation([i % 2 for i in range(pairs)])
    specs = []
    for idx, opponent in enumerate(opponents):
        specs.append(
            dict(
                opponent=int(opponent),
                style=styles[idx],
                ladder_seat=int(seats[idx]),
                simulator_seed=rng.integers(1, 65536, 4).tolist(),
                seat_seeds=rng.integers(0, 2**31, 2).tolist(),
            )
        )
    return [dict(pair=i, **specs[j]) for i, j in enumerate(rng.permutation(pairs))]


def mode_for(spec, arm, side):
    if side == spec["ladder_seat"]:
        return arm
    return spec["style"]


def team_order(ladder, row, spec):
    teams = [ladder, row["packed"]]
    return teams if spec["ladder_seat"] == 0 else teams[::-1]


def check_audit(audit, width):
    if (
        audit["opponent_width_requested"] != width
        or audit["opponent_diversity"]
        or "selective_blend" in audit
        or audit.get("own_prior_cutoff", 0.01) != 0.01
    ):
        raise ValueError("Played search treatment differs from the specified opponent width")


def configured_search(width):
    def run(*args, selective_blend, **kwargs):
        wanted = width if selective_blend else None
        result, audit = search_public_rust(
            *args,
            **kwargs,
            opponent_actions=wanted,
            opponent_diversity=False,
            selective_blend=False,
            record_replies=True,
        )
        check_audit(audit, wanted or kwargs["actions"])
        return result, audit

    return run


@torch.no_grad()
def sampled_wire(game, side, model, selection_seed):
    obs, mask, minimum, mapping = game.observation(side)
    rng = np.random.default_rng(selection_seed)
    req = _ChoiceRequest(
        0, side, obs, mask, minimum, mapping, None, torch.from_numpy(rng.random(2))
    )
    _, _, choice = _joint_choices(model, [req], game.space)[0]
    return choice


def cheap_move(game, side, model, mode, spec, seq, clock):
    row = base.snapshot(game, side)
    start = time.monotonic()
    state = clock.state(start)
    kind = base.classify(game, side, row["kind"])
    limit = budget_seconds(state, kind, base.CONFIG, now=start)
    search_seed, select_seed = base.decision_seeds(spec, side, seq)
    legal = {str(c) for c in game.battle.legal_choices(side)}
    raw = base.raw_choice(game, side, model)
    selected = sampled_wire(game, side, model, select_seed) if mode == "sampled_v5" else raw
    choice = selected if selected in legal else raw
    elapsed = time.monotonic() - start
    clock.debit(elapsed)
    row.update(
        sequence=seq,
        selective=False,
        search_seed=search_seed,
        selection_seed=select_seed,
        clock_kind=kind,
        budget_s=limit.seconds,
        bank_before_s=state.bank_s,
        grace_before_s=state.grace_s,
        turn_cap_s=state.turn_cap_s,
        elapsed_s=elapsed,
        bank_after_s=min(clock.total_s, STARTING_BANK_S),
        grace_after_s=max(0.0, clock.total_s - STARTING_BANK_S),
        guard_reason="none",
        search_requested=False,
        search=None,
        error=None,
        raw=raw,
        choice=choice,
        source=mode,
        sampled=selected,
        sample_fallback=selected != choice,
    )
    return row


def identity(signature):
    return tuple(
        (part[0], part[1], part[3])
        if part[0] == "move"
        else (part[0], base_species(part[1]))
        if part[0] == "switch"
        else tuple(part)
        for part in signature
    )


def reply_record(game, evaluated, group):
    """Attach post-choice coverage. Neither policy receives the actual other choice."""
    if len(group) != 2:
        return None
    own = next(r for r in group if r["side"] == evaluated)
    opponent = next(r for r in group if r["side"] != evaluated)
    if own["kind"] != "move" or opponent["kind"] != "move" or own["search"] is None:
        return None
    worlds = own["search"]["audit"].get("opponent_replies", [])
    if not worlds:
        return None
    moves, species = _extract_rust_request_meta(game.battle.request(opponent["side"]))
    target = identity(_reply_signature(opponent["choice"], moves, species))
    # Public ladder coverage ignores targets. Offline submission supplies the exact identity.
    covered = {}
    mass = {}
    for field in ("baseline", "selected"):
        matches = [any(identity(sig) == target for sig in world[field]) for world in worlds]
        covered[field] = any(matches)
        mass[field] = sum(
            float(w["weight"]) for w, match in zip(worlds, matches, strict=True) if match
        )
    return dict(
        target=[list(p) for p in target], covered=covered, world_mass=mass, turn=own["turn"]
    )


def play(worker, tag, model, teams, spec, arm, width, budget=base.BUDGET):
    game = base.PublicGame(worker, tag, teams, spec["simulator_seed"], budget)
    clocks = [base.VirtualClock(), base.VirtualClock()]
    sequences = [0, 0]
    steps = []
    replies = []
    try:
        with patch.object(base, "search_public_rust", configured_search(width)):
            for _ in range(1000):
                if game.battle.over:
                    break
                group = []
                for side in range(2):
                    kind = game.battle.request_kind(side)
                    if kind == "wait":
                        continue
                    mode = mode_for(spec, arm, side)
                    if (
                        mode in ("greedy_v5", "sampled_v5")
                        and kind == "move"
                        and len(game.battle.legal_choices(side)) > 1
                    ):
                        row = cheap_move(
                            game, side, model, mode, spec, sequences[side], clocks[side]
                        )
                    else:
                        row = base.guarded_choice(
                            game, side, model, mode == "wider", spec, sequences[side], clocks[side]
                        )
                    row["mode"] = mode
                    if row["error"]:
                        raise RuntimeError(f"Search exception: {row['error']}")
                    group.append(row)
                    sequences[side] += 1
                if not group:
                    raise ValueError("No actionable request in unfinished game")
                coverage = reply_record(game, spec["ladder_seat"], group)
                if coverage is not None:
                    replies.append(coverage)
                game.step({r["side"]: r["choice"] for r in group})
                steps.append(group)
        if not game.battle.over:
            raise ValueError("Battle did not finish")
        return dict(
            arm=arm,
            winner=game.battle.winner,
            turn=int(game.battle.turn),
            preview=[r["choice"] for r in steps[0]],
            steps=steps,
            replies=replies,
            public_log_sha256=base.log_digest(game.battle.log("spectator")),
        )
    finally:
        game.close()


def verify_leg(worker, tag, model, teams, spec, leg, width, budget=base.BUDGET):
    """Replay all original choices, independently reconstructing raw policy and reply labels."""
    game = base.PublicGame(worker, tag, teams, spec["simulator_seed"], budget)
    clocks = [base.VirtualClock(), base.VirtualClock()]
    sequences = [0, 0]
    replies = []
    try:
        if leg["preview"] != [r["choice"] for r in leg["steps"][0]]:
            raise ValueError("Preview mismatch")
        for group in leg["steps"]:
            expected_sides = [s for s in range(2) if game.battle.request_kind(s) != "wait"]
            if game.battle.over or expected_sides != [r["side"] for r in group]:
                raise ValueError("Request mismatch")
            for row in group:
                side = row["side"]
                mode = mode_for(spec, leg["arm"], side)
                clock = clocks[side]
                if any(row[k] != v for k, v in base.snapshot(game, side).items()):
                    raise ValueError("Observation or legal request mismatch")
                if (
                    row["mode"] != mode
                    or row["selective"] != (mode == "wider")
                    or row["sequence"] != sequences[side]
                    or [row["search_seed"], row["selection_seed"]]
                    != base.decision_seeds(spec, side, sequences[side])
                ):
                    raise ValueError("Treatment or seed mismatch")
                sequences[side] += 1
                state = clock.state(0.0)
                kind = base.classify(game, side, row["kind"])
                limit = budget_seconds(state, kind, base.CONFIG, now=0.0)
                if (
                    row["clock_kind"] != kind
                    or row["budget_s"] != limit.seconds
                    or row["bank_before_s"] != state.bank_s
                    or row["grace_before_s"] != state.grace_s
                    or row["turn_cap_s"] != state.turn_cap_s
                    or not math.isfinite(row["elapsed_s"])
                    or row["elapsed_s"] < 0
                ):
                    raise ValueError("Clock state mismatch")
                clock.debit(row["elapsed_s"])
                if row["bank_after_s"] != min(clock.total_s, STARTING_BANK_S) or row[
                    "grace_after_s"
                ] != max(0.0, clock.total_s - STARTING_BANK_S):
                    raise ValueError("Bank accounting mismatch")
                legal = {str(c) for c in game.battle.legal_choices(side)}
                if row["choice"] not in legal or row["raw"] not in legal or row["error"]:
                    raise ValueError("Illegal or failed recorded decision")
                raw_move = (
                    row["kind"] == "move" and len(legal) > 1 and mode in ("greedy_v5", "sampled_v5")
                )
                wants_search = row["kind"] == "move" and len(legal) > 1 and not raw_move
                if row["search_requested"] != wants_search:
                    raise ValueError("Unexpected search eligibility")
                if raw_move:
                    raw = base.raw_choice(game, side, model)
                    selected = (
                        sampled_wire(game, side, model, row["selection_seed"])
                        if mode == "sampled_v5"
                        else raw
                    )
                    if (
                        row["raw"] != raw
                        or row["sampled"] != selected
                        or row["choice"] != (selected if selected in legal else raw)
                    ):
                        raise ValueError("Opponent policy replay differs")
                elif row["search"] is not None:
                    if not wants_search or row["guard_reason"] != "none":
                        raise ValueError("Late or unrequested search")
                    search = row["search"]
                    check_audit(search["audit"], width if mode == "wider" else budget.actions)
                    result = base.ReplicaSearchResult(
                        tuple(search["actions"]),
                        tuple(search["probabilities"]),
                        search["value"],
                        (),
                        (),
                        0.0,
                    )
                    picked, idx, mapped = base.mapped_choice(
                        game, side, result, search["audit"], row["selection_seed"]
                    )
                    if (
                        row["choice"] != (picked or row["raw"])
                        or idx != search["selected_index"]
                        or mapped != search["mapped"]
                    ):
                        raise ValueError("Search mapping mismatch")
                elif row["choice"] != row["raw"]:
                    raise ValueError("Raw fallback differs")
            coverage = reply_record(game, spec["ladder_seat"], group)
            if coverage is not None:
                replies.append(coverage)
            game.step({r["side"]: r["choice"] for r in group})
        if (
            replies != leg["replies"]
            or not game.battle.over
            or game.battle.winner != leg["winner"]
            or game.battle.turn != leg["turn"]
            or base.log_digest(game.battle.log("spectator")) != leg["public_log_sha256"]
        ):
            raise ValueError("Coverage or terminal outcome mismatch")
    finally:
        game.close()


def clustered(rows):
    if not rows:
        return None
    original = np.array([r["scores"][0] for r in rows])
    wider = np.array([r["scores"][1] for r in rows])
    changes = wider - original
    mean = float(changes.mean())
    clusters = defaultdict(list)
    for row, delta in zip(rows, changes, strict=True):
        clusters[tuple(row["base_roster"])].append(float(delta))
    k, n = len(clusters), len(rows)
    interval = None
    if k > 1:
        squared = sum(sum(x - mean for x in group) ** 2 for group in clusters.values())
        half = 1.96 * (squared * k / (k - 1)) ** 0.5 / n
        interval = [max(-1.0, mean - half), min(1.0, mean + half)]
    return dict(
        pairs=n,
        rosters=k,
        original=float(original.mean()),
        wider=float(wider.mean()),
        delta=mean,
        approx_ci95=interval,
        changed_pairs=int(np.count_nonzero(changes)),
    )


def summarize(rows):
    clocks = {}
    for arm in ("original", "wider"):
        actions = [
            r
            for row in rows
            for leg in row["legs"]
            if leg["arm"] == arm
            for group in leg["steps"]
            for r in group
            if r["side"] == row["spec"]["ladder_seat"]
        ]
        searched = [r for r in actions if r["search_requested"]]
        returned = [r["search"]["audit"] for r in searched if r["search"] is not None]
        coverage = [
            x for row in rows for leg in row["legs"] if leg["arm"] == arm for x in leg["replies"]
        ]
        clocks[arm] = dict(
            search_requests=len(searched),
            guard_reasons=dict(Counter(r["guard_reason"] for r in searched)),
            fallback=sum(r["source"] == "raw_fallback" for r in searched),
            trimmed=sum(a.get("budget_trimmed", False) for a in returned),
            effective_widths=dict(Counter(a["opponent_width_effective"] for a in returned)),
            search_p50_s=float(np.median([r["elapsed_s"] for r in searched])) if searched else None,
            search_p95_s=float(np.percentile([r["elapsed_s"] for r in searched], 95))
            if searched
            else None,
            minimum_bank_s=min(r["bank_after_s"] for r in actions),
            coverage=dict(
                n=len(coverage),
                baseline=sum(x["covered"]["baseline"] for x in coverage),
                selected=sum(x["covered"]["selected"] for x in coverage),
            ),
        )
    return dict(
        overall=clustered(rows),
        training_disjoint=clustered([r for r in rows if not r["training_roster"]]),
        training_overlap=clustered([r for r in rows if r["training_roster"]]),
        by_style={
            style: clustered([r for r in rows if r["spec"]["style"] == style]) for style in STYLES
        },
        clocks=clocks,
    )


def plan(rows, args):
    base.readiness()
    if digest(base.CHECKPOINT) != base.LADDER_SHA256:
        raise ValueError("Frozen V5 C weights changed")
    paths = [
        __file__,
        pool.__file__,
        base.__file__,
        "offline/arena_v51.py",
        "selfplay/v5_teacher_data.py",
        "src/vgc/clock.py",
        "src/vgc/models.py",
        "src/vgc/agent.py",
        "src/vgc/rl/rust_search.py",
        "src/vgc/rl/replica_search.py",
        "src/vgc/rl/v5_live.py",
        "data/usage/set_priors.json",
        "data/usage/spreads.json",
        "data/champions/mechanics_catalog.json",
    ]
    return dict(
        seed=args.seed,
        pairs=args.pairs,
        width=args.width,
        styles=list(STYLES),
        team_sha256=digest(base.TEAM),
        checkpoint_sha256=base.LADDER_SHA256,
        roster_sha256=json_digest(rows),
        budget=asdict(base.BUDGET),
        sources={str(Path(p).resolve().relative_to(Path.cwd())): digest(p) for p in paths},
        schedule=schedule(rows, args.pairs, args.seed),
    )


def play_pair(worker, model, spec, roster, ladder, width):
    teams = team_order(ladder, roster, spec)
    legs = [
        play(worker, f"coverage-{spec['pair']}-{arm}", model, teams, spec, arm, width)
        for arm in ("original", "wider")
    ]
    if legs[0]["preview"] != legs[1]["preview"]:
        raise ValueError("Paired preview differs")
    return dict(
        spec=spec,
        base_roster=roster["base_roster"],
        training_roster=roster["training_roster"],
        legs=legs,
        scores=[
            0.5 if leg["winner"] is None else float(leg["winner"] == spec["ladder_seat"])
            for leg in legs
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pool", type=Path, default=pool.OUT)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--seed", type=int, default=SEED)
    parser.add_argument("--width", type=int, choices=(12, 16, 24), default=24)
    parser.add_argument("--shard", type=int, choices=(0, 1), default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.pairs < 1:
        parser.error("--pairs must be positive")
    torch.set_num_threads(1)
    rows = pool.verify(args.pool)
    expected = plan(rows, args)
    output = args.out
    output.mkdir(parents=True, exist_ok=True)
    plan_file = output / "plan.json"
    with (output / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if plan_file.exists():
            if json.loads(plan_file.read_text()) != expected:
                raise ValueError("Frozen run plan changed")
        elif args.verify:
            raise ValueError("Missing run plan")
        else:
            save_json(plan_file, expected)
    model = load_parent(base.CHECKPOINT)
    ladder = base.TEAM.read_text().strip()
    result = []
    with base.ReplicaRustWorker() as worker:
        for spec in expected["schedule"]:
            idx = spec["pair"]
            if not args.verify and idx % 2 != args.shard:
                continue
            path = output / f"pair-{idx:03d}.json"
            roster = rows[spec["opponent"]]
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not path.exists() and not args.verify:
                    row = play_pair(worker, model, spec, roster, ladder, args.width)
                    save_json(path, dict(**row, plan_sha256=json_digest(expected)))
                row = json.loads(path.read_text())
                if (
                    row["spec"] != spec
                    or row["plan_sha256"] != json_digest(expected)
                    or row["base_roster"] != roster["base_roster"]
                    or row["training_roster"] != roster["training_roster"]
                ):
                    raise ValueError("Pair identity mismatch")
                if (
                    [leg["arm"] for leg in row["legs"]] != ["original", "wider"]
                    or row["legs"][0]["preview"] != row["legs"][1]["preview"]
                    or row["scores"]
                    != [
                        0.5
                        if leg["winner"] is None
                        else float(leg["winner"] == spec["ladder_seat"])
                        for leg in row["legs"]
                    ]
                ):
                    raise ValueError("Pair outcomes mismatch")
                if args.verify:
                    for leg in row["legs"]:
                        verify_leg(
                            worker,
                            f"coverage-{idx}-{leg['arm']}",
                            model,
                            team_order(ladder, roster, spec),
                            spec,
                            leg,
                            args.width,
                        )
                    result.append(row)
                print(
                    f"{'verified' if args.verify else 'complete'} pair {idx} {spec['style']} {row['scores']}",
                    flush=True,
                )
    if args.verify:
        if len(list(output.glob("pair-*.json"))) != args.pairs:
            raise ValueError("Unexpected pair files")
        summary = summarize(result)
        save_json(output / "summary.json", summary)
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
