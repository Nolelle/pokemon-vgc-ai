"""Seat-swapped, clock-guarded V5 C search comparison on expanded development rosters."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import asdict, dataclass
import fcntl
from hashlib import sha256
from importlib.metadata import version
import json
import math
from pathlib import Path
import threading
import time

import numpy as np
import torch

from offline.arena_v51 import _summary
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM
from selfplay.distill_search_rust import (
    _build_legal_signature_index,
    translate_search_choice_to_battle,
)
from selfplay.v5_rollouts import readiness, roster
from selfplay.v5_teacher import digest, json_digest, load_parent, load_pools, save_json
from selfplay.v5_teacher_data import PublicGame, SearchBudget, raw_choice
from vgc.agent import _move_kind
from vgc.clock import (
    MAX_FIRST_TURN_S,
    MAX_TURN_S,
    STARTING_BANK_S,
    STARTING_GRACE_S,
    TICK_S,
    ClockState,
    WorkerSlot,
    bind_cancel,
    bind_deadline,
    budget_seconds,
    run_with_deadline,
)
from vgc.models import PolicyConfig
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.replica_search import ReplicaSearchResult
from vgc.rl.rust_search import search_public_rust, select_search_action_index
from vgc.team_scope import bind_own_team

BUDGET = SearchBudget(worlds=10, actions=8, seeds=4, iterations=2000, rollout_turns=1)
CONFIG = PolicyConfig()
DEFAULT_SEED = 20261220


@dataclass
class VirtualClock:
    """Charge only this seat's thinking, conservatively rounded up to server ticks."""

    total_s: float = STARTING_BANK_S + STARTING_GRACE_S
    preview: bool = True

    def state(self, now):
        return ClockState(
            bank_s=min(self.total_s, STARTING_BANK_S),
            turn_cap_s=min(self.total_s, MAX_FIRST_TURN_S if self.preview else MAX_TURN_S),
            grace_s=max(0.0, self.total_s - STARTING_BANK_S),
            updated_at=now,
        )

    def debit(self, seconds):
        ticks = math.ceil(max(0.0, seconds) / TICK_S - 1e-9) * TICK_S
        self.total_s = max(0.0, self.total_s - ticks)
        if self.preview:
            # Showdown's first new-turn update clamps unused grace to the starting bank.
            self.preview = False
            self.total_s = min(self.total_s, STARTING_BANK_S)


def schedule(opponents, pairs, seed):
    """Balanced randomized blocks; each roster appears once in each complete block."""
    rng = np.random.default_rng(seed)
    rows = []
    while len(rows) < pairs:
        for opponent in rng.permutation(opponents):
            rows.append(
                dict(
                    pair=len(rows),
                    opponent=int(opponent),
                    simulator_seed=rng.integers(1, 65536, 4).tolist(),
                    seat_seeds=rng.integers(0, 2**31, 2).tolist(),
                )
            )
            if len(rows) == pairs:
                break
    return rows


def decision_seeds(spec, side, sequence):
    # Use separate random streams for worlds and mixture selection. Divergent actions
    # in earlier requests cannot shift later requests' per-seat randomness.
    rng = np.random.default_rng(np.random.SeedSequence([spec["seat_seeds"][side], sequence]))
    return rng.integers(0, 2**31, 2).tolist()


def log_digest(lines):
    return sha256("\n".join(lines).encode()).hexdigest()


def snapshot(game, side):
    kind = game.battle.request_kind(side)
    legal = list(game.battle.legal_choices(side))
    if not legal:
        raise ValueError("Actionable own-seat request has no legal choice")
    obs = game.battle.encode_rich(side) if kind == "team_preview" else game.observation(side)[0]
    return dict(
        side=side,
        turn=int(game.battle.turn),
        kind=kind,
        observation_sha256=sha256(obs.tobytes()).hexdigest(),
        public_history_sha256=log_digest(game.prior[side]),
        legal_sha256=json_digest(sorted(str(c) for c in legal)),
        legal_count=len(legal),
    )


@torch.no_grad()
def preview_choice(game, side, model):
    mask = np.zeros(game.space.preview_size, dtype=bool)
    for choice in game.battle.legal_choices(side):
        mask[game.space.encode(choice) - game.space.joint_size] = True
    idx = model.choose_preview_index(game.battle.encode_rich(side), mask)
    return str(game.space.decode(game.space.joint_size + idx))


def mapped_choice(game, side, result, audit, selection_seed):
    """Replicate the live selection and ordered candidate fallback against the legal request."""
    if audit.get("cancelled"):
        return None, None, []
    probs = np.asarray(result.probabilities, dtype=float)
    if (
        not len(probs)
        or len(probs) != len(result.actions)
        or not np.isfinite(probs).all()
        or (probs < 0).any()
        or not np.isclose(probs.sum(), 1.0)
        or not np.isfinite(result.value)
    ):
        raise ValueError("Malformed public search output")
    chosen = select_search_action_index(result, np.random.default_rng(selection_seed))
    by_sig, true_moves, true_species = _build_legal_signature_index(game.battle, side)
    mapped = [
        translate_search_choice_to_battle(
            wire,
            game.battle,
            side,
            root_slot_moves=audit.get("root_slot_moves"),
            root_team_species=audit.get("root_team_species"),
            true_slot_moves=true_moves,
            true_team_species=true_species,
            legal_by_sig=by_sig,
        )
        for wire in result.actions
    ]
    wires = [None if choice is None else str(choice) for choice in mapped]
    wire = wires[chosen] or next((w for w in wires if w is not None), None)
    return wire, int(chosen), wires


@torch.no_grad()
def run_search(game, side, model, selective, search_seed, selection_seed):
    bind_own_team(game.teams[side])
    result, audit = search_public_rust(
        game.db.battles[f"p{side + 1}"],
        game.teams[side],
        model,
        mirror=game.mirror[side],
        memory=game.memory[side],
        seed=search_seed,
        **asdict(game.budget),
        selective_blend=selective,
    )
    wire, selected, mapped = mapped_choice(game, side, result, audit, selection_seed)
    row = dict(
        actions=list(result.actions),
        probabilities=[float(p) for p in result.probabilities],
        value=float(result.value),
        audit=audit,
        selected_index=selected,
        mapped=mapped,
    )
    return wire, row


def classify(game, side, kind):
    if kind == "team_preview":
        return "preview"
    if kind == "force_switch":
        return "forced_switch"
    return _move_kind(game.db.battles[f"p{side + 1}"])


def guarded_choice(game, side, model, selective, spec, sequence, clock):
    row = snapshot(game, side)
    clock_kind = classify(game, side, row["kind"])
    started = time.monotonic()
    state = clock.state(started)
    budget = budget_seconds(state, clock_kind, CONFIG, now=started)
    search_seed, selection_seed = decision_seeds(spec, side, sequence)
    legal = {str(c) for c in game.battle.legal_choices(side)}
    raw = None

    def fallback():
        nonlocal raw
        if raw is None:
            if len(legal) == 1:
                raw = next(iter(legal))
            elif clock_kind == "preview":
                raw = preview_choice(game, side, model)
            else:
                raw = raw_choice(game, side, model)
        return raw

    search_requested = row["kind"] == "move" and len(legal) > 1
    search = None
    error = None
    guard_reason = "none"
    if search_requested:
        cancel = threading.Event()
        slot = WorkerSlot()
        deadline = started + budget.seconds

        def decide():
            bind_cancel(cancel)
            bind_deadline(deadline)
            return run_search(game, side, model, selective, search_seed, selection_seed)

        result = run_with_deadline(
            decide, lambda: (fallback(), None), budget, slot=slot, owner=side, cancel=cancel
        )
        elapsed = time.monotonic() - started
        guard_reason = result.reason
        if result.error is not None:
            error = repr(result.error)
        if result.reason != "none":
            cancel.set()
        cleanup = time.monotonic()
        # Do not mutate a public view while the expired guard worker still owns it.
        # Its late output is never used and its cleanup is not charged as thinking time.
        while slot.busy():
            if time.monotonic() - cleanup > 60:
                raise RuntimeError("Timed-out search worker did not release its public view")
            time.sleep(0.01)
        choice, search = result.value
        if choice is None:
            choice = fallback()
    else:
        choice = fallback()
        elapsed = time.monotonic() - started

    if choice not in legal or raw not in legal:
        raise ValueError("Decision or fallback absent from the true own-seat legal request")
    clock.debit(elapsed)
    row.update(
        sequence=sequence,
        selective=selective,
        search_seed=search_seed,
        selection_seed=selection_seed,
        clock_kind=clock_kind,
        budget_s=budget.seconds,
        bank_before_s=state.bank_s,
        grace_before_s=state.grace_s,
        turn_cap_s=state.turn_cap_s,
        elapsed_s=elapsed,
        bank_after_s=min(clock.total_s, STARTING_BANK_S),
        grace_after_s=max(0.0, clock.total_s - STARTING_BANK_S),
        guard_reason=guard_reason,
        search_requested=search_requested,
        search=search,
        error=error,
        raw=raw,
        choice=choice,
        source=(
            "search"
            if search is not None and search["mapped"] and any(search["mapped"])
            else "raw_fallback"
            if search_requested
            else "preview"
            if clock_kind == "preview"
            else "raw_cheap"
        ),
    )
    after = snapshot(game, side)
    if any(row[k] != v for k, v in after.items()):
        raise ValueError("Search mutated the live own-seat observation or legal request")
    return row


def play(worker, tag, model, teams, spec, selective_seat, budget=BUDGET):
    game = PublicGame(worker, tag, teams, spec["simulator_seed"], budget)
    clocks = [VirtualClock(), VirtualClock()]
    sequences = [0, 0]
    steps = []
    try:
        for _ in range(1000):
            if game.battle.over:
                break
            rows = []
            for side in range(2):
                if game.battle.request_kind(side) == "wait":
                    continue
                row = guarded_choice(
                    game, side, model, side == selective_seat, spec, sequences[side], clocks[side]
                )
                sequences[side] += 1
                rows.append(row)
            if not rows:
                raise ValueError("Game has no actionable requests")
            game.step({r["side"]: r["choice"] for r in rows})
            steps.append(rows)
        if not game.battle.over:
            raise ValueError("Battle did not complete within 1000 request groups")
        return dict(
            selective_seat=selective_seat,
            winner=game.battle.winner,
            turn=int(game.battle.turn),
            preview=[r["choice"] for r in steps[0]],
            public_log_sha256=log_digest(game.battle.log("spectator")),
            steps=steps,
        )
    finally:
        game.close()


def verify_leg(worker, tag, teams, spec, leg, budget=BUDGET):
    """Independent playback of the actual submitted choices, request views and clock ledger."""
    game = PublicGame(worker, tag, teams, spec["simulator_seed"], budget)
    clocks = [VirtualClock(), VirtualClock()]
    sequences = [0, 0]
    try:
        if leg["preview"] != [r["choice"] for r in leg["steps"][0]]:
            raise ValueError("Preview record differs from submitted choices")
        for group in leg["steps"]:
            sides = [s for s in range(2) if game.battle.request_kind(s) != "wait"]
            if game.battle.over or sides != [r["side"] for r in group] or not sides:
                raise ValueError("Playback request groups differ")
            for row in group:
                side = row["side"]
                clock = clocks[side]
                expected = snapshot(game, side)
                if any(row[k] != v for k, v in expected.items()):
                    raise ValueError("Playback observation, history or legal choices differ")
                if (
                    row["sequence"] != sequences[side]
                    or row["selective"] != (side == leg["selective_seat"])
                    or [row["search_seed"], row["selection_seed"]]
                    != decision_seeds(spec, side, sequences[side])
                ):
                    raise ValueError("Playback policy arm or seeds differ")
                sequences[side] += 1
                expected_kind = classify(game, side, row["kind"])
                state = clock.state(0.0)
                limit = budget_seconds(state, expected_kind, CONFIG, now=0.0)
                if (
                    row["clock_kind"] != expected_kind
                    or row["bank_before_s"] != state.bank_s
                    or row["grace_before_s"] != state.grace_s
                    or row["turn_cap_s"] != state.turn_cap_s
                    or row["budget_s"] != limit.seconds
                    or not math.isfinite(row["elapsed_s"])
                    or row["elapsed_s"] < 0
                ):
                    raise ValueError("Playback clock state differs")
                clock.debit(row["elapsed_s"])
                if row["bank_after_s"] != min(clock.total_s, STARTING_BANK_S) or row[
                    "grace_after_s"
                ] != max(0.0, clock.total_s - STARTING_BANK_S):
                    raise ValueError("Playback bank debit differs")
                legal = {str(c) for c in game.battle.legal_choices(side)}
                if row["choice"] not in legal or row["raw"] not in legal:
                    raise ValueError("Playback choice is illegal")
                requested = row["kind"] == "move" and len(legal) > 1
                if row["search_requested"] != requested:
                    raise ValueError("Playback search eligibility differs")
                search = row["search"]
                if search is not None:
                    if row["guard_reason"] != "none" or not requested:
                        raise ValueError("Search result survived a failed or skipped guard")
                    result = ReplicaSearchResult(
                        actions=tuple(search["actions"]),
                        probabilities=tuple(search["probabilities"]),
                        value=search["value"],
                        opponent_probabilities=(),
                        opponent_actions=(),
                        exploitability=0.0,
                    )
                    picked, idx, mapped = mapped_choice(
                        game, side, result, search["audit"], row["selection_seed"]
                    )
                    if (
                        idx != search["selected_index"]
                        or mapped != search["mapped"]
                        or row["choice"] != (picked or row["raw"])
                        or row["source"] != ("search" if picked is not None else "raw_fallback")
                    ):
                        raise ValueError("Playback mixture selection or candidate mapping differs")
                elif row["choice"] != row["raw"]:
                    raise ValueError("Fallback or cheap choice differs from raw")
            game.step({r["side"]: r["choice"] for r in group})
        if (
            not game.battle.over
            or game.battle.winner != leg["winner"]
            or game.battle.turn != leg["turn"]
            or log_digest(game.battle.log("spectator")) != leg["public_log_sha256"]
        ):
            raise ValueError("Playback terminal outcome differs")
    finally:
        game.close()


def summarize(rows, roster_ids):
    results = [dict(teams=[0, row["opponent"] + 1], winners=row["winners"]) for row in rows]
    scores = _summary(results, [tuple(r) for r in roster_ids])
    counts = {mode: Counter() for mode in ("original", "selective")}
    times = {mode: [] for mode in counts}
    banks = {mode: [] for mode in counts}
    ladder = Counter()
    for row in rows:
        for leg in row["legs"]:
            ladder["selective" if leg["selective_seat"] == 0 else "original"] += (
                0.5 if leg["winner"] is None else int(leg["winner"] == 0)
            )
            for r in (r for group in leg["steps"] for r in group):
                mode = "selective" if r["selective"] else "original"
                c = counts[mode]
                times[mode].append(r["elapsed_s"])
                banks[mode].append(r["bank_after_s"])
                c["decisions"] += 1
                c["search_requested"] += r["search_requested"]
                c["source_" + r["source"]] += 1
                c["guard_" + r["guard_reason"]] += 1
                c["elapsed_s"] += r["elapsed_s"]
                c["bank_exhausted_requests"] += r["bank_before_s"] == 0
                if r["search"] is not None:
                    audit = r["search"]["audit"]
                    c["trimmed"] += bool(audit.get("budget_trimmed"))
                    blend = audit.get("selective_blend")
                    if blend:
                        c["blend_applied"] += blend["applied"]
                        c["blend_" + blend["reason"]] += 1
    interval = scores["approx_ci95"]
    return dict(
        **scores,
        threshold_passed=scores["score"] > 0.5 and interval is not None and interval[0] > 0.5,
        counters={name: dict(c) for name, c in counts.items()},
        timing={
            mode: dict(
                p50_s=float(np.median(t)),
                p95_s=float(np.percentile(t, 95)),
                max_s=max(t),
                min_bank_s=min(banks[mode]),
            )
            for mode, t in times.items()
        },
        ladder_team_scores={mode: ladder[mode] / len(rows) for mode in counts},
        pair_scores=[r["score"] for r in results],
    )


def inputs(args):
    readiness()
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError("Frozen ladder checkpoint changed")
    _, pool = load_pools()
    team = TEAM.read_text().strip()
    opponents = [t for t, _ in pool]
    roster_ids = [roster(t) for t in [team, *opponents]]
    if len(set(roster_ids)) != 49:
        raise ValueError("Expected ladder roster and 48 distinct development rosters")
    paths = (
        __file__,
        "selfplay/v5_teacher_data.py",
        "selfplay/distill_search_rust.py",
        "src/vgc/agent.py",
        "src/vgc/clock.py",
        "src/vgc/models.py",
        "src/vgc/rl/rust_search.py",
        "src/vgc/rl/selective_search.py",
        "src/vgc/rl/v5_live.py",
        "src/vgc/rl/replica_engine.py",
        "data/usage/set_priors.json",
        "data/usage/spreads.json",
        "data/champions/mechanics_catalog.json",
    )
    plan = dict(
        seed=args.seed,
        pairs=args.pairs,
        checkpoint_sha256=LADDER_SHA256,
        team_sha256=digest(TEAM),
        pool_sha256=json_digest(pool),
        versions={name: version(name) for name in ("pikapro", "torch", "numpy", "poke-env")},
        budget=asdict(BUDGET),
        clock={k: v for k, v in asdict(CONFIG).items() if k.startswith("clock_")},
        sources={str(Path(p).resolve().relative_to(Path.cwd())): digest(p) for p in paths},
        rosters=[list(r) for r in roster_ids],
        schedule=schedule(len(opponents), args.pairs, args.seed),
    )
    return team, opponents, plan


def pair_path(out, pair):
    return out / f"pair-{pair:04}.json"


def load_pair(path, spec, plan_digest):
    row = json.loads(path.read_text())
    if (
        row["spec"] != spec
        or row["plan_sha256"] != plan_digest
        or [leg["selective_seat"] for leg in row["legs"]] != [0, 1]
        or row["winners"] != [leg["winner"] for leg in row["legs"]]
        or row["legs"][0]["preview"] != row["legs"][1]["preview"]
    ):
        raise ValueError(f"Unmatched pair record {path}")
    return row


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--pairs", type=int, default=96)
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument("--shards", type=int, default=1)
    parser.add_argument("--shard", type=int, default=0)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args(argv)
    if args.pairs < 1 or not 0 <= args.shard < args.shards:
        parser.error("Expected positive pairs and 0 <= shard < shards")
    torch.set_num_threads(1)
    team, opponents, plan = inputs(args)
    args.out.mkdir(parents=True, exist_ok=True)
    plan_file = args.out / "plan.json"
    with (args.out / "plan.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        if plan_file.exists():
            if json.loads(plan_file.read_text()) != plan:
                raise ValueError("Existing run plan differs; use a new run directory")
        elif args.verify:
            raise ValueError("Verification requires an existing frozen plan")
        else:
            save_json(plan_file, plan)
    plan_digest = json_digest(plan)
    specs = plan["schedule"]
    if not args.verify:
        model = load_parent(CHECKPOINT)
        specs = [s for s in specs if s["pair"] % args.shards == args.shard]
    records = []
    with ReplicaRustWorker() as worker:
        for spec in specs:
            pair = spec["pair"]
            teams = [team, opponents[spec["opponent"]]]
            path = pair_path(args.out, pair)
            with path.with_suffix(".lock").open("a") as lock:
                fcntl.flock(lock, fcntl.LOCK_EX)
                if not args.verify and not path.exists():
                    legs = [play(worker, f"pair-{pair}-{s}", model, teams, spec, s) for s in (0, 1)]
                    save_json(
                        path,
                        dict(
                            spec=spec,
                            plan_sha256=plan_digest,
                            legs=legs,
                            winners=[leg["winner"] for leg in legs],
                        ),
                    )
                row = load_pair(path, spec, plan_digest)
                if args.verify:
                    for leg in row["legs"]:
                        verify_leg(worker, f"pair-{pair}-{leg['selective_seat']}", teams, spec, leg)
                    records.append(dict(**spec, legs=row["legs"], winners=row["winners"]))
                print(
                    f"{'verified' if args.verify else 'completed'} pair {pair} winners={row['winners']}",
                    flush=True,
                )
    if args.verify:
        if len(list(args.out.glob("pair-*.json"))) != args.pairs:
            raise ValueError("Unexpected extra pair files")
        summary = summarize(records, plan["rosters"])
        save_json(args.out / "summary.json", dict(plan_sha256=plan_digest, **summary))
        print(json.dumps(summary, indent=2), flush=True)


if __name__ == "__main__":
    main()
