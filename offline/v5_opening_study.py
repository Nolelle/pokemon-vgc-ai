"""Paired turn-one V5 choices on held-out rosters with the actual ladder team."""

from __future__ import annotations

import argparse
from dataclasses import replace
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import torch

from offline.arena_v51 import _ChoiceRequest, _joint_choices
from offline.v52_audit import interval
from offline.v52_continue import _check_fork
from selfplay.order_rollouts import _forced_pairs, _projected_log
from selfplay.v5_rollouts import readiness, roster
from selfplay.v5_teacher import digest, json_digest, load_pools, save_json
from selfplay.v5_teacher_data import PublicGame, SearchBudget, choose_preview, map_search_result
from vgc.rl.context_order import ContextOrder
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_search import (
    _choice_str_from_slots,
    _factored_mask_for_battle,
    select_search_action_index,
)
from vgc.rl.v5_live import V5LivePolicy, load_live_rust_policy


TEAM = Path("teams/md_ladder_01.packed.txt")
CHECKPOINT = Path("runs/v5_extended/12600000/C/policy_1500000.pt")
LADDER_SHA256 = "4b6f888b998048ab7985c942c93398278c408a2d82702c1bfa8c99656f3ccbd9"
LEADS = {
    "Froslass/Sneasler": ("Froslass", "Sneasler"),
    "Salamence/Sneasler": ("Salamence", "Sneasler"),
}
METHODS = ("policy", "second_policy", "search4", "search8")


def opening_schedule(pool, count, previews, seed):
    """Use the same opponent roster, opening seed and preview RNG for both lead packages."""
    rng = np.random.default_rng(seed)
    opponents = rng.permutation(len(pool))[:count].tolist()
    rows = []
    for opponent in opponents:
        for repeat in range(previews):
            common = dict(
                opponent=opponent,
                preview_draw=repeat,
                side=repeat % 2,
                simulator_seed=rng.integers(1, 65536, 4).tolist(),
                preview_seed=int(rng.integers(0, 2**31)),
                search_seed=int(rng.integers(0, 2**31)),
            )
            for lead in LEADS:
                rows.append(dict(**common, lead=lead))
    return rows


@torch.no_grad()
def forced_preview(game, side, policy, team, lead):
    """Maximize the frozen preview preference conditional on the requested ordered leads."""
    species = [(mon.split("|")[1] or mon.split("|")[0]) for mon in team.split("]")]
    first, second = [species.index(name) for name in LEADS[lead]]
    orders = policy.preview_orders.cpu().numpy()
    allowed = (orders[:, 0] == first) & (orders[:, 1] == second)
    if not allowed.any():
        raise ValueError(f"No team preview contains requested leads {lead}")
    obs = torch.from_numpy(game.battle.encode_rich(side)[None]).to(policy.device)
    logits = policy.preview_logits(policy.encode_board(obs))[0].cpu().numpy()
    index = int(np.argmax(np.where(allowed, logits, -np.inf)))
    wire = str(game.space.decode(game.space.joint_size + index))
    chosen = [species[i] for i in orders[index]]
    if tuple(chosen[:2]) != LEADS[lead]:
        raise ValueError("Preview failed to preserve requested lead")
    return wire, chosen


@torch.no_grad()
def policy_opening(game, side, model):
    """Match live `rust`: request the top four joint actions and use the first."""
    obs, mask, minimum, mapping = game.observation(side)
    pairs, probs, _ = model.top_joint_actions(obs, mask, minimum, game.space, limit=4)
    wires = [_choice_str_from_slots(*pair, game.space, mapping) for pair in pairs]
    legal = {str(c) for c in game.battle.legal_choices(side)}
    if len(wires) < 2 or len(wires) != len(set(wires)) or not set(wires) <= legal:
        raise ValueError("The opening policy yielded invalid joint choices")
    return wires, probs.tolist()


@torch.no_grad()
def choose_opening(game, side, model, seed, budget, baseline):
    # Same seed in both widths, including the live mixture selector's random draw.
    rng = np.random.default_rng(seed)
    game.budget = budget
    started = time.monotonic()
    result, audit = game.search(side, model, rng)
    elapsed = time.monotonic() - started
    mapped = map_search_result(game, side, result, audit)
    saved = dict(
        worlds=audit.get("searched", 0),
        value=float(result.value),
        candidate_actions=list(result.actions),
        candidate_probs=list(result.probabilities),
        fallback=mapped is None,
        elapsed_seconds=elapsed,
    )
    if mapped is None:
        return baseline, saved
    mapped_result = replace(result, actions=tuple(mapped), probabilities=tuple(mapped.values()))
    choice = mapped_result.actions[select_search_action_index(mapped_result, rng)]
    saved["mapped"] = mapped
    return choice, saved


@torch.no_grad()
def roots(model, team, pool, schedule, budget):
    cases, rows = [], []
    with ReplicaRustWorker() as worker:
        for index, spec in enumerate(schedule):
            side = spec["side"]
            opponent = pool[spec["opponent"]][0]
            teams = [team, opponent] if side == 0 else [opponent, team]
            game = PublicGame(worker, f"opening-{index}", teams, spec["simulator_seed"], budget)
            try:
                our_preview, brought = forced_preview(game, side, model, team, spec["lead"])
                foe_preview = choose_preview(
                    game, 1 - side, model, np.random.default_rng(spec["preview_seed"])
                )
                game.step({side: our_preview, 1 - side: foe_preview})
                if game.battle.turn != 1 or any(
                    game.battle.request_kind(s) != "move" for s in (0, 1)
                ):
                    raise ValueError("Expected a simultaneous turn-one decision")
                obs, _, _, _ = game.observation(side)
                policy, policy_probs = policy_opening(game, side, model)
                opening = game.battle.fork()
                picked, audits = {}, {}
                for width in (4, 8):
                    picked[width], audits[width] = choose_opening(
                        game,
                        side,
                        model,
                        spec["search_seed"],
                        replace(budget, actions=width),
                        policy[0],
                    )
                # Public reconstruction and all simulated alternatives must leave the actual root intact.
                _check_fork(opening, game.battle)
                np.testing.assert_array_equal(obs, game.observation(side)[0])
                candidates = [policy[0], policy[1], picked[4], picked[8]]
                if not set(candidates) <= {str(c) for c in opening.legal_choices(side)}:
                    raise ValueError("Candidate action absent from true own-seat legal request")
                cases.append((opening, side, candidates))
                opponents = [
                    entry.split("|")[1] or entry.split("|")[0] for entry in opponent.split("]")
                ]
                foe_order = foe_preview.split()[1]
                foe_brought = [opponents[int(i) - 1] for i in foe_order]
                rows.append(
                    dict(
                        **spec,
                        opponent_roster=list(roster(opponent)),
                        our_preview=our_preview,
                        our_brought=brought,
                        opponent_preview=foe_preview,
                        opponent_lead=foe_brought[:2],
                        candidates=candidates,
                        observation_sha256=hashlib.sha256(obs.tobytes()).hexdigest(),
                        policy_wires=policy,
                        policy_shortlist_probs=policy_probs,
                        searches=audits,
                    )
                )
            finally:
                game.close()
            if (index + 1) % 16 == 0 or index + 1 == len(schedule):
                print(f"opening public choices {index + 1}/{len(schedule)}", flush=True)
    return cases, rows


def request(game_index, side, battle, history, prior, draw):
    """Only current seat's own rich view and projected event prefix reach the continuation policy."""
    lines = _projected_log(battle, side, prior)
    history.observe(lines[len(prior) :])
    rich = battle.encode_rich(side)
    mask, min_switches, mapping = _factored_mask_for_battle(battle, side, battle.space, rich)
    forced = None
    if battle.request_kind(side) == "force_switch":
        forced = _forced_pairs(battle, side, battle.space, mask, mapping)
        mask[: battle.space.slot_size] = False
        mask[list(forced)] = True
    obs = history.encode(rich, side)
    req = _ChoiceRequest(
        game_index, side, obs, mask, min_switches, mapping, forced, torch.from_numpy(draw)
    )
    return req, lines


def turn_one_faints(battle, side, boundary):
    counts = [0, 0]
    events = battle.log("spectator")
    for line in events[boundary:]:
        if line.startswith("|faint|"):
            seat = line.split("|", 3)[2][:2]
            if seat not in ("p1", "p2"):
                raise ValueError("Unrecognized faint event")
            counts[int(seat[1]) - 1] += 1
    return [counts[side], counts[1 - side]]


def _continue(model, cases, flat_ids, seeds, action_seeds, repeats, output, faints, replies):
    # One independent terminal seed and random stream for each opening/repeat.
    # All candidate branches share the exact same opponent opening reply and
    # subsequent uniform draws by seat and action-request number.
    draws = np.stack(
        [np.random.default_rng(int(seed)).random((2, 1001, 2)) for seed in action_seeds]
    )
    games, metadata, root_jobs = [], [], []
    aliases = {}
    histories, prefixes = {}, {}
    for i, flat in enumerate(flat_ids):
        index, repeat = divmod(flat, repeats)
        root, side, choices = cases[index]
        # Aliased choices are one identical treatment; reuse the exact branch.
        branch_ids = {}
        for method, wire in enumerate(choices):
            if wire in branch_ids:
                aliases[index, repeat, method] = branch_ids[wire]
                continue
            ident = len(games)
            branch_ids[wire] = ident
            aliases[index, repeat, method] = ident
            branch = root.fork(seed=seeds[i].tolist())
            if repeat == 0:
                _check_fork(root, branch)
            games.append(branch)
            metadata.append((i, index, repeat, side, wire))
            for s in (0, 1):
                histories[ident, s], prefixes[ident, s] = ContextOrder(), []
        # Sample the opponent's reply from the original root before revealing any candidate.
        job, _ = request(i, 1 - side, root, ContextOrder(), [], draws[i, 1 - side, 0])
        root_jobs.append(job)
    space = games[0].space
    sampled = {i: wire for i, _, wire in _joint_choices(model, root_jobs, space)}
    for ident, (i, index, repeat, side, wire) in enumerate(metadata):
        battle = games[ident]
        boundary = len(battle.log("spectator"))
        reply = sampled[i]
        replies[index][repeat] = reply
        instructions = {side: wire, 1 - side: reply}
        for s in (0, 1):
            if instructions[s] not in {str(c) for c in battle.legal_choices(s)}:
                raise ValueError("Illegal opening treatment or opponent reply")
        for s in (0, 1):
            battle.submit(s, instructions[s])
        # Save the complete first-resolution faint count, before any later choice.
        for method in range(len(METHODS)):
            if aliases[index, repeat, method] == ident:
                faints[index, repeat, method] = turn_one_faints(battle, side, boundary)
    requests = np.zeros((len(games), 2), dtype=int)
    for _ in range(1000):
        if all(b.over for b in games):
            break
        jobs = []
        for ident, battle in enumerate(games):
            if battle.over:
                continue
            i = metadata[ident][0]
            for s in (0, 1):
                if battle.request_kind(s) == "wait":
                    continue
                key = ident, s
                requests[key] += 1
                job, prefixes[key] = request(
                    ident, s, battle, histories[key], prefixes[key], draws[i, s, requests[key]]
                )
                jobs.append(job)
        if not jobs:
            raise ValueError("Opening continuation stalled")
        for ident, side, wire in _joint_choices(model, jobs, space):
            battle = games[ident]
            if wire not in {str(c) for c in battle.legal_choices(side)}:
                raise ValueError("Continuation selected an illegal action")
            battle.submit(side, wire)
    if not all(b.over for b in games):
        raise ValueError("Unfinished terminal continuation")
    for (index, repeat, method), ident in aliases.items():
        winner = games[ident].winner
        side = metadata[ident][3]
        output[index, repeat, method] = 0.5 if winner is None else float(winner == side)
    return len(games)


@torch.no_grad()
def continue_cases(model, cases, repeats, seed, batch=64):
    """Fresh paired terminal simulations using a frozen V5 policy on both seats."""
    rng = np.random.default_rng(seed)
    total = len(cases) * repeats
    seeds = rng.integers(1, 65536, (total, 4))
    action_seeds = rng.integers(0, 2**63, total)
    scores = np.full((len(cases), repeats, len(METHODS)), -1, dtype=np.float32)
    faints = np.full((*scores.shape, 2), -1, dtype=np.int8)
    replies = [[None] * repeats for _ in cases]
    branches = 0
    for start in range(0, total, batch):
        end = min(start + batch, total)
        branches += _continue(
            model,
            cases,
            range(start, end),
            seeds[start:end],
            action_seeds[start:end],
            repeats,
            scores,
            faints,
            replies,
        )
        if end % (batch * 4) == 0 or end == total:
            print(
                f"opening independent repeats {end}/{total}; unique branches {branches}", flush=True
            )
    if (scores < 0).any() or (faints < 0).any() or any(w is None for row in replies for w in row):
        raise ValueError("Incomplete terminal evidence")
    return (
        scores,
        faints,
        replies,
        seeds.reshape(len(cases), repeats, 4),
        action_seeds.reshape(len(cases), repeats),
        branches,
    )


def summarize(rows):
    points = np.asarray([row["terminal"] for row in rows])
    faints = np.asarray([row["turn_one_faints"] for row in rows])
    if points.ndim != 3 or points.shape[2] != len(METHODS) or faints.shape != (*points.shape, 2):
        raise ValueError("Opening evidence shape mismatch")
    if not np.isin(points, [0.0, 0.5, 1.0]).all() or (faints < 0).any():
        raise ValueError("Invalid outcome evidence")
    # Repeated previews/seeds and both lead packages versus the same opponent roster share a cluster.
    groups = [tuple(row["opponent_roster"]) for row in rows]
    means = points.mean(1)
    change = {}
    for other, baseline in ((1, 0), (2, 0), (3, 0), (3, 2)):
        key = f"{METHODS[other]}_minus_{METHODS[baseline]}"
        diff = means[:, other] - means[:, baseline]
        change[key] = interval(diff, groups)
        changed = np.asarray(
            [row["candidates"][other] != row["candidates"][baseline] for row in rows]
        )
        change[key]["changed"] = int(changed.sum())
        if changed.any():
            change[key]["changed_only"] = interval(
                diff[changed], [group for group, yes in zip(groups, changed, strict=True) if yes]
            )
    # Cross-fit a descriptive hindsight chooser across independent halves. It is
    # a headroom diagnostic; its choices require terminal evidence unavailable live.
    a, b = [x.mean(1) for x in np.split(points, 2, axis=1)]
    indices = np.arange(len(rows))
    headroom = 0.5 * (b[indices, a.argmax(1)] - b[:, 0] + a[indices, b.argmax(1)] - a[:, 0])
    return dict(
        roots=len(rows),
        opponent_clusters=len(set(groups)),
        repeats=int(points.shape[1]),
        scores={name: float(means[:, i].mean()) for i, name in enumerate(METHODS)},
        differences=change,
        crossfit_headroom=interval(headroom, groups),
        first_turn_own_faint_rate={
            name: float((faints[:, :, i, 0] > 0).mean()) for i, name in enumerate(METHODS)
        },
        first_turn_foe_faint_rate={
            name: float((faints[:, :, i, 1] > 0).mean()) for i, name in enumerate(METHODS)
        },
        search_fallbacks={
            str(width): sum(row["searches"][str(width)]["fallback"] for row in rows)
            for width in (4, 8)
        },
    )


def results_summary(rows):
    return dict(
        pooled=summarize(rows),
        by_lead={lead: summarize([r for r in rows if r["lead"] == lead]) for lead in LEADS},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, default=CHECKPOINT)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=18260000)
    parser.add_argument("--opponents", type=int, default=48)
    parser.add_argument("--previews", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=12)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--draws", type=int, default=2)
    parser.add_argument("--batch", type=int, default=64)
    args = parser.parse_args(argv)
    if not (
        1 <= args.opponents <= 48
        and 1 <= args.previews <= 4
        and 2 <= args.repeats <= 32
        and args.repeats % 2 == 0
        and 1 <= args.batch <= 128
    ):
        parser.error(
            "Use bounded opponent/preview/repeat/batch counts, and an even terminal repeat count"
        )
    torch.set_num_threads(1)
    readiness()
    _, pool = load_pools()
    team = TEAM.read_text().strip()
    if roster(team) in {roster(t) for t, _ in pool}:
        raise ValueError("Ladder roster intersects evaluation roster pool")
    sha = digest(args.checkpoint)
    if args.checkpoint == CHECKPOINT and sha != LADDER_SHA256:
        raise ValueError("Frozen public ladder checkpoint identity changed")
    model = load_live_rust_policy(args.checkpoint, device="cpu", auto_expand_dex=False)
    if (
        not isinstance(model, V5LivePolicy)
        or model.move_scale != 0.1
        or not model.expects_context_obs
    ):
        raise ValueError("Expected V5 C")
    budget = SearchBudget(
        worlds=args.worlds, actions=4, seeds=args.draws, iterations=2000, rollout_turns=1
    )
    schedule = opening_schedule(pool, args.opponents, args.previews, args.seed)
    plan = dict(
        checkpoint=str(args.checkpoint),
        checkpoint_sha256=sha,
        team_sha256=digest(TEAM),
        pool_sha256=json_digest(pool),
        source_sha256=digest(Path(__file__)),
        seed=args.seed,
        terminal_seed=args.seed + 1,
        opponents=args.opponents,
        previews=args.previews,
        repeats=args.repeats,
        search_worlds=args.worlds,
        search_draws=args.draws,
        search_iterations=budget.iterations,
        search_rollout_turns=budget.rollout_turns,
        batch=args.batch,
        methods=METHODS,
        schedule=schedule,
    )
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "plan.json", plan)
    start = time.monotonic()
    cases, rows = roots(model, team, pool, schedule, budget)
    search_seconds = time.monotonic() - start
    start = time.monotonic()
    scores, faints, replies, seeds, action_seeds, branches = continue_cases(
        model, cases, args.repeats, plan["terminal_seed"], args.batch
    )
    for i, row in enumerate(rows):
        row.update(
            terminal=scores[i].tolist(),
            turn_one_faints=faints[i].tolist(),
            opponent_replies=replies[i],
            terminal_simulator_seeds=seeds[i].tolist(),
            terminal_action_seeds=action_seeds[i].tolist(),
        )
        row["searches"] = {str(k): v for k, v in row["searches"].items()}
    summary = results_summary(rows)
    save_json(
        args.out / "results.json",
        dict(
            plan=plan,
            rows=rows,
            summary=summary,
            distinct_terminal_branches=branches,
            search_seconds=search_seconds,
            continuation_seconds=time.monotonic() - start,
        ),
    )
    print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
