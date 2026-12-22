"""Matched public-only midgame reply selection and independent terminal ranking audit."""

from __future__ import annotations

import argparse
from hashlib import sha256
from pathlib import Path
import time

import numpy as np
import torch

from offline.arena_v51 import _joint_choices
from offline.v52_continue import _check_fork
from offline.v5_midgame_continue import continue_cases
from offline.v5_midgame_search import (
    FORECAST_SOURCE,
    MODES,
    NoMatrix,
    fit_forecasts,
    forecast,
    run_search,
)
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM, request
from selfplay.v5_rollouts import readiness, roster
from selfplay.v5_teacher import digest, json_digest, load_pools, save_json
from selfplay.v5_teacher_data import PublicGame, SearchBudget, choose_preview
from vgc.rl.context_order import ContextOrder
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import _choice_str_from_slots
from vgc.rl.v5_live import load_live_rust_policy


TARGETS = (2, 3, 4, 5)


def root_schedule(pool, opponents, turns, seed):
    rng = np.random.default_rng(seed)
    return [
        dict(
            opponent=int(i),
            target_turn=int(turn),
            side=(k + j) % 2,
            collection_seed=int(rng.integers(0, 2**31)),
            search_seed=int(rng.integers(0, 2**31)),
        )
        for k, i in enumerate(rng.permutation(len(pool))[:opponents])
        for j, turn in enumerate(turns)
    ]


@torch.no_grad()
def collect_root(worker, tag, model, teams, seed, side, target, budget):
    rng = np.random.default_rng(seed)
    sim_seed = rng.integers(1, 65536, 4).tolist()
    game = PublicGame(worker, tag, teams, sim_seed, budget)
    try:
        preview = {i: choose_preview(game, i, model, rng) for i in (0, 1)}
        game.step(preview)
        trace = []
        for _ in range(60):
            if game.battle.over:
                game.close()
                return None, "ended_before_target"
            kinds = [game.battle.request_kind(s) for s in (0, 1)]
            if game.battle.turn >= target and kinds == ["move", "move"]:
                return game, dict(
                    simulator_seed=sim_seed,
                    preview=list(preview.values()),
                    trace=trace,
                    realized_turn=int(game.battle.turn),
                )
            jobs = []
            for i, kind in enumerate(kinds):
                if kind == "wait":
                    continue
                job, _ = request(0, i, game.battle, ContextOrder(), [], rng.random(2))
                np.testing.assert_array_equal(job.obs, game.observation(i)[0])
                jobs.append(job)
            choices = {i: wire for _, i, wire in _joint_choices(model, jobs, game.space)}
            if not choices or any(
                wire not in {str(c) for c in game.battle.legal_choices(i)}
                for i, wire in choices.items()
            ):
                raise ValueError("Source game produced an illegal or missing action")
            trace.append([choices.get(i) for i in (0, 1)])
            game.step(choices)
        game.close()
        return None, "too_many_requests"
    except BaseException:
        game.close()
        raise


def raw_first(game, side, model):
    # At a regular move request use the actual live top-four joint policy decoder.
    obs, mask, minimum, mapping = game.observation(side)
    pairs, _, _ = model.top_joint_actions(obs, mask, minimum, game.space, limit=4)
    if not pairs:
        raise ValueError("Policy returned no opening pair")
    choice = _choice_str_from_slots(*pairs[0], game.space, mapping)
    if choice not in {str(c) for c in game.battle.legal_choices(side)}:
        raise ValueError("Live joint-choice decoder yielded an illegal action")
    return choice


@torch.no_grad()
def choose_roots(model, pool, team, schedule, fit, budget, seed):
    cases, rows = [], []
    with ReplicaRustWorker() as worker:
        for index, spec in enumerate(schedule):
            side = spec["side"]
            opponent = pool[spec["opponent"]][0]
            teams = [team, opponent] if side == 0 else [opponent, team]
            attempt_rng = np.random.default_rng(spec["collection_seed"])
            rejected = []
            for attempt in range(10):
                game_seed = int(attempt_rng.integers(0, 2**31))
                game, trace = collect_root(
                    worker,
                    f"midgame-{index}-{attempt}",
                    model,
                    teams,
                    game_seed,
                    side,
                    spec["target_turn"],
                    budget,
                )
                if game is None:
                    rejected.append(trace)
                    continue
                try:
                    root = game.battle.fork()
                    obs = game.observation(side)[0]
                    raw = raw_first(game, side, model)
                    predictions = forecast(game, side, model, fit)
                    try:
                        baseline = run_search(game, side, model, spec["search_seed"], raw)
                    except NoMatrix:
                        rejected.append("no_regular_matrix")
                        continue
                    variants = {"incumbent": baseline}
                    for mode in MODES[1:]:
                        variants[mode] = run_search(
                            game,
                            side,
                            model,
                            spec["search_seed"],
                            raw,
                            baseline=baseline,
                            mode=mode,
                            predictions=predictions,
                        )
                    _check_fork(root, game.battle)
                    np.testing.assert_array_equal(obs, game.observation(side)[0])
                    if (
                        raw_first(game, side, model) != raw
                        or forecast(game, side, model, fit) != predictions
                    ):
                        raise ValueError("Source observation or forecast changed during search")
                    candidates = list(
                        dict.fromkeys(
                            [raw, *[w for w in baseline["mapped_actions"] if w is not None]]
                        )
                    )
                    choices = [v["choice"] for v in variants.values()]
                    if not set(candidates + choices) <= {
                        str(c) for c in root.legal_choices(side)
                    } or not set(choices) <= set(candidates):
                        raise ValueError(
                            "Candidate mapping or choice is not legal and common to variants"
                        )
                    rows.append(
                        dict(
                            **spec,
                            **trace,
                            rejected=rejected,
                            attempt=attempt,
                            game_seed=game_seed,
                            roster=list(roster(opponent)),
                            obs_sha256=sha256(obs.tobytes()).hexdigest(),
                            raw=raw,
                            candidates=candidates,
                            predictions=predictions,
                            searches=variants,
                        )
                    )
                    cases.append((root, side, candidates))
                    break
                finally:
                    game.close()
            else:
                raise ValueError(f"Could not obtain eligible root {index}: {rejected}")
            if (index + 1) % 12 == 0 or index + 1 == len(schedule):
                print(f"midgame public interventions {index + 1}/{len(schedule)}", flush=True)
    return cases, rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=19260000)
    parser.add_argument("--opponents", type=int, default=48)
    parser.add_argument("--turns", type=int, nargs="+", default=list(TARGETS))
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--batch", type=int, default=32)
    args = parser.parse_args(argv)
    if not (
        1 <= args.opponents <= 48
        and 1 <= len(args.turns) <= 4
        and all(2 <= t <= 6 for t in args.turns)
        and 2 <= args.repeats <= 24
        and args.repeats % 2 == 0
        and 1 <= args.batch <= 64
    ):
        parser.error("Expected bounded midgame panel and even repeat count")
    torch.set_num_threads(1)
    readiness()
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError("Frozen ladder model changed")
    model = load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)
    _, pool = load_pools()
    team = TEAM.read_text().strip()
    if roster(team) in {roster(t) for t, _ in pool}:
        raise ValueError("Ladder roster in held-out pool")
    fit = fit_forecasts(LADDER_SHA256)
    schedule = root_schedule(pool, args.opponents, args.turns, args.seed)
    budget = SearchBudget(worlds=4, actions=8, seeds=2, iterations=2000, rollout_turns=1)
    plan = dict(
        seed=args.seed,
        terminal_seed=args.seed + 1,
        checkpoint_sha256=LADDER_SHA256,
        team_sha256=digest(TEAM),
        pool_sha256=json_digest(pool),
        forecast_source_sha256=digest(FORECAST_SOURCE),
        forecast=dict(
            frozen_cutoff=fit["frozen_cutoff"],
            public_cutoff=fit["public_cutoff"],
            labels=fit["labels"],
            opponents=fit["opponents"],
            model=[v.tolist() for v in fit["model"]],
        ),
        sources={
            str(p): digest(p)
            for p in (
                Path(__file__),
                Path("offline/v5_midgame_search.py"),
                Path("offline/v5_midgame_continue.py"),
                Path("offline/v5_switch_study.py"),
                Path("offline/v5_reply_study.py"),
                Path("selfplay/v5_teacher_data.py"),
                Path("src/vgc/rl/rust_search.py"),
                Path("src/vgc/rl/v5_live.py"),
            )
        },
        opponents=args.opponents,
        turns=args.turns,
        repeats=args.repeats,
        batch=args.batch,
        schedule=schedule,
        budget=budget.__dict__,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "plan.json", plan)
    start = time.monotonic()
    cases, rows = choose_roots(model, pool, team, schedule, fit, budget, args.seed)
    root_seconds = time.monotonic() - start
    save_json(args.out / "roots.json", dict(plan=plan, rows=rows))
    start = time.monotonic()
    points, replies, seeds, draws, branches = continue_cases(
        model, cases, args.repeats, plan["terminal_seed"], args.batch
    )
    for i, row in enumerate(rows):
        # Opponent true request is used only here, after interventions were fixed,
        # to label sampled replies for the coverage diagnostic.
        from offline.audit_ladder_decisions import wire_signature
        from vgc.rl.rust_search import _extract_rust_request_meta

        root, side, _ = cases[i]
        moves, species = _extract_rust_request_meta(root.request(1 - side))
        row.update(
            terminal=points[i].tolist(),
            opponent_replies=replies[i],
            opponent_reply_signatures=[wire_signature(w, moves, species) for w in replies[i]],
            terminal_simulator_seeds=seeds[i].tolist(),
            terminal_action_seeds=draws[i].tolist(),
        )
    save_json(
        args.out / "results.json",
        dict(
            plan=plan,
            rows=rows,
            distinct_terminal_branches=branches,
            root_seconds=root_seconds,
            continuation_seconds=time.monotonic() - start,
        ),
    )
    print(f"completed {len(rows)} roots and {branches} distinct terminal branches", flush=True)


if __name__ == "__main__":
    main()
