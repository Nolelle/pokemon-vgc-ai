#!/usr/bin/env python
"""Audit matrix search against partially observable opponent choices in saved ladder games.

Inference replays only the recorded player-visible prefix, then compares plans against
later public execution evidence. A match identifies a move or switch by slot, never a
submitted target. The counterfactual measures sensitivity on sampled worlds, not what
would have happened in the real battle. The JSONL journal resumes per decision.
"""

from __future__ import annotations

import argparse
import asyncio
import fcntl
import hashlib
import json
import subprocess
import sys
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pikapro
import pikapro._pikapro
import pikapro.rl
import torch

from vgc.actions import choice_wire_message, enumerate_joint_orders
from vgc.battle_state_replay import _replay_player, canonical_json
from vgc.bc.replay_supervision import audit_raw_log, build_supervision
from vgc.models import PolicyConfig
from vgc.replay_parse import parse_replay
from vgc.rl import rust_search as search
from vgc.rl.rust_policy import load_rust_policy
from vgc.rl.search_guidance import checkpoint_sha256
from vgc.team_scope import bind_own_team

REPO = Path(__file__).resolve().parents[1]
SESSIONS = ("20261209T195951Z", "20261210T003620Z")
CHAMPION = "runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt"
SCHEMA = "vgc-ladder-decision-audit-v1"


def milliseconds(start):
    return round((perf_counter() - start) * 1000, 2)


def read_json(path):
    return json.loads(Path(path).read_text())


def decision_key(row):
    return row["battle_tag"], row["decision_sequence"]


def read_journal(handle, header):
    """Reject mixed runs and repair only an interrupted final write."""
    handle.seek(0)
    lines = handle.readlines()
    if lines and not lines[-1].endswith("\n"):
        handle.seek(sum(len(line.encode("utf-8")) for line in lines[:-1]))
        handle.truncate()
        lines.pop()
    if not lines:
        append_record(handle, header)
        return {}
    if json.loads(lines[0]) != header:
        raise ValueError("journal settings or source changed. Use a new --out path.")
    return {decision_key(row): row for row in map(json.loads, lines[1:])}


def append_record(handle, row):
    handle.seek(0, 2)
    handle.write(json.dumps(row, sort_keys=True, allow_nan=False, ensure_ascii=True) + "\n")
    handle.flush()


def source_identity():
    git = ["git", "-C", str(REPO)]
    diff = subprocess.check_output(
        [*git, "diff", "--binary", "HEAD", "--", "src/vgc", "data/champions", "data/usage"]
    )
    return {
        "commit": subprocess.check_output([*git, "rev-parse", "HEAD"], text=True).strip(),
        "local_changes_sha256": hashlib.sha256(diff).hexdigest(),
        "audit_sha256": checkpoint_sha256(Path(__file__)),
        "pikapro_version": getattr(pikapro, "__version__", "unknown"),
        "pikapro_binary_sha256": checkpoint_sha256(Path(pikapro._pikapro.__file__)),
        "torch_version": torch.__version__,
    }


def select_games(args):
    counts = Counter()
    with args.ladder_log.open() as handle:
        for line in handle:
            if not line.strip():
                continue
            row = json.loads(line)
            session = row.get("session_id")
            if session not in args.sessions:
                continue
            counts[session] += 1
            game = counts[session]
            if args.game and game not in args.game:
                continue
            if args.outcome != "all" and not row.get({"win": "won", "loss": "lost"}[args.outcome]):
                continue
            yield row, game
    if missing := set(args.sessions).difference(counts):
        raise ValueError(f"sessions missing from ladder log: {sorted(missing)}")


def protocol_evidence(bundle):
    """Build outcome-side labels separately from the sequence used for inference."""
    log = "\n".join("|".join(message) for message in bundle["messages"])
    parsed = parse_replay(bundle["battle_tag"], None, log)
    audit = audit_raw_log(log)
    opponent = "p2" if bundle["player_side"] == "p1" else "p1"
    records = {
        row["log_line"]: row
        for row in parsed.records
        if row["player"] == opponent and row["decision_kind"] == "turn"
    }
    turn_markers = {}
    marker = None
    for index, message in enumerate(bundle["messages"], start=1):
        if message[:2] == ["", "turn"]:
            marker = index - 1
        turn_markers[index] = marker
    return records, turn_markers, audit, parsed.fail_reason


def observed_components(record, audit):
    """Conservative origin-slot labels, with reasons for all absent components."""
    result = []
    supervision = build_supervision(record, {}, audit)
    for slot in range(2):
        key = f"slot{slot}"
        move = supervision["targets"]["move"][slot]
        switch = supervision["targets"]["switch_destination"][slot]
        status = record["action_status"].get(key)
        action = record["action"].get(key, {})
        if move is not None:
            result.append({"kind": "move", "id": move, "mega": bool(action.get("mega"))})
        elif switch is not None:
            result.append({"kind": "switch", "id": switch})
        elif status == "no_action_required":
            result.append({"kind": "pass"})
        else:
            result.append(
                {
                    "kind": "unknown",
                    "reason": supervision["reasons"].get(action.get("kind"), [status, status])[
                        slot
                    ],
                }
            )
    return result


def wire_signature(wire, moves, species):
    parts = wire.removeprefix("/choose ").split(",")
    parts += ["pass"] * (2 - len(parts))
    return tuple(
        search._parse_pikapro_slot(part, slot, moves, species) for slot, part in enumerate(parts)
    )


def matches(component, sig):
    kind = component["kind"]
    if kind == "unknown":
        return False
    if kind != sig[0]:
        return False
    if kind == "pass":
        return True
    if kind == "switch":
        return search._base_species_id(component["id"]) == search._base_species_id(sig[1])
    return component["id"] == sig[1] and component["mega"] == sig[3]


def move_present(component, slot, moves):
    return component["kind"] == "move" and slot < len(moves) and component["id"] in moves[slot]


@dataclass
class SearchedWorld:
    root: object
    weight: float
    columns: tuple[str, ...]
    probabilities: tuple[float, ...]


class AuditMirror(search.RustExactMirror):
    """Retain every built world so that filtered worlds can be counted explicitly."""

    def __init__(self, team, worlds):
        super().__init__(team, PolicyConfig(exact_search_total_hypotheses=worlds))
        self.built = []

    def build(self, battle, hypothesis=None, *, memory=None):
        root = super().build(battle, hypothesis, memory=memory)
        self.built.append((root, float(hypothesis.weight)))
        return root


def reproduce_search(battle, team, policy, memory, args, seed):
    mirror = AuditMirror(team, args.worlds)
    worlds = []
    original_solver = search.search_sampled_worlds

    def capture(public_observation, sampled, *positional, **keywords):
        result = original_solver(public_observation, sampled, *positional, **keywords)
        worlds[:] = [
            SearchedWorld(world.state, float(world.weight), columns, probabilities)
            for world, columns, probabilities in zip(
                sampled, result.opponent_actions, result.opponent_probabilities, strict=True
            )
        ]
        return result

    # The solver sees the exact surviving worlds in result order. Using the first N
    # hypotheses would silently mislabel columns if the search drops an earlier world.
    start = perf_counter()
    try:
        with patch.object(search, "search_sampled_worlds", side_effect=capture):
            result, audit = search.search_public_rust(
                battle,
                team,
                policy,
                memory=memory,
                mirror=mirror,
                seed=seed,
                worlds=args.worlds,
                actions=args.actions,
                seeds=args.seeds,
                iterations=args.iterations,
                rollout_turns=args.rollout_turns,
            )
    finally:
        mirror.close()
    return result, audit, mirror.built, worlds, milliseconds(start)


def raw_policy_pick(channel, policy, space, battle, legal):
    if not channel.needs_action:
        return {"status": "no_channel_request"}
    start = perf_counter()
    pairs, _, value = policy.top_joint_actions(
        channel.obs, channel.mask, channel.min_switches, space, limit=4
    )
    order = None
    if pairs:
        wire = str(channel.choice(list(pairs[0])))
        order = search.match_pikapro_choice_to_order(wire, battle, legal)
    return {
        "status": "ok" if order is not None else "no_legal_pick",
        "value": value,
        "elapsed_ms": milliseconds(start),
        "wire": choice_wire_message(order) if order is not None else None,
    }


def coverage(built, searched_worlds, components):
    searched = {id(w.root): w for w in searched_worlds}
    rows, contexts = [], []
    complete = all(part["kind"] != "unknown" for part in components)
    for index, (root, weight) in enumerate(built):
        state, side = root.battle, root.opp_side_idx
        moves, species = search._extract_rust_request_meta(state.request(side))
        legal = tuple(map(str, state.legal_choices(side)))
        world = searched.get(id(root))
        columns = world.columns if world else ()
        sigs = {
            wire: wire_signature(wire, moves, species) for wire in dict.fromkeys((*legal, *columns))
        }

        def matched_wires(wires, slots):
            return [
                wire for wire in wires if all(matches(components[i], sigs[wire][i]) for i in slots)
            ]

        def stats(slots):
            legal_hits = matched_wires(legal, slots)
            col_hits = matched_wires(columns, slots)
            mass = (
                sum(
                    p
                    for wire, p in zip(columns, world.probabilities, strict=True)
                    if wire in col_hits
                )
                if world
                else None
            )
            return {
                "legal_variants": len(legal_hits),
                "searched_variants": len(col_hits),
                "search_mass": mass,
            }, legal_hits

        slot_stats = []
        for i, component in enumerate(components):
            if component["kind"] == "unknown":
                slot_stats.append(None)
                continue
            plan, _ = stats((i,))
            plan["move_in_request"] = (
                move_present(component, i, moves) if component["kind"] == "move" else None
            )
            slot_stats.append(plan)
        joint, observed = stats((0, 1)) if complete else (None, [])
        rows.append(
            {
                "world": index,
                "weight": weight,
                "used_in_search": world is not None,
                "slots": slot_stats,
                "joint": joint,
                "opponent_columns": [
                    {"wire": wire, "plan": sigs[wire], "probability": prob}
                    for wire, prob in zip(columns, world.probabilities, strict=True)
                ]
                if world
                else [],
            }
        )
        if world and observed:
            contexts.append((index, world, observed, joint["searched_variants"] == 0))
    return rows, contexts


def rollout_values(root, own, opponent, policy, space, seeds, rollout_turns):
    """Evaluate equally seeded, unregularized counterfactuals from one verified world."""
    states = []
    for our_wire in own:
        for their_wire in opponent:
            for seed in seeds:
                branch = root.battle.fork(seed=seed)
                branch.submit(root.our_side_idx, our_wire)
                if not branch.over:
                    branch.submit(root.opp_side_idx, their_wire)
                states.append(branch)
    search._batch_resolve_forced_switches(
        states, [root.battle.turn] * len(states), root, policy, space
    )
    for _ in range(rollout_turns):
        pending = [state for state in states if not state.over]
        search._batch_step_policy_rollout(pending, [root] * len(pending), policy, space)
    values = np.zeros(len(states))
    pending_indices = []
    for index, state in enumerate(states):
        if not state.over:
            pending_indices.append(index)
        elif state.winner is not None:
            values[index] = 1.0 if state.winner == root.our_side_idx else -1.0
    if pending_indices:
        observations = np.stack(
            [root.encode_obs(states[index], root.our_side_idx) for index in pending_indices]
        )
        values[pending_indices] = search._batched_values_from_obs(policy, observations)
    return values.reshape(len(own), len(opponent), len(seeds)).mean(axis=2)


def counterfactuals(
    contexts, result, battle, legal, raw_wire, played_wire, policy, space, args, seed
):
    rng = np.random.default_rng(seed)
    seeds = [tuple(map(int, rng.integers(0, 2**16, size=4))) for _ in range(args.seeds)]
    exclusions = Counter()
    output = []
    for index, world, observed, omitted in contexts:
        root = world.root
        if len(observed) > args.max_reply_variants:
            exclusions["too_many_target_variants"] += 1
            continue
        req_moves, req_species = search._extract_rust_request_meta(
            root.battle.request(root.our_side_idx)
        )
        # Only admit own alternatives that round-trip to the actual Showdown request.
        root_choices = {}
        sendable = set()
        for choice in root.battle.legal_choices(root.our_side_idx):
            wire = str(choice)
            mapped = search.match_pikapro_choice_to_order(
                wire,
                battle,
                legal,
                slot_moves=req_moves,
                team_species=req_species,
            )
            if mapped is not None:
                root_choices.setdefault(choice_wire_message(mapped), wire)
                sendable.add(wire)
        own = [choice for choice in result.actions if choice in sendable]
        if not own:
            exclusions["no_legal_search_row"] += 1
            continue
        references = {
            "search": result.actions[int(np.argmax(result.probabilities))],
            "raw": root_choices.get(raw_wire),
            "played": root_choices.get(played_wire),
        }
        for wire in references.values():
            if wire in sendable and wire not in own:
                own.append(wire)
        opponents = list(dict.fromkeys([*world.columns, *observed]))
        matrix = rollout_values(root, own, opponents, policy, space, seeds, args.rollout_turns)
        observed_values = matrix[:, [opponents.index(wire) for wire in observed]]
        searched_values = matrix[:, : len(world.columns)]
        # Hindsight oracle is confined to admitted alternatives and to each specific
        # world/reply assignment. Report bounds over every compatible assignment.
        best_values = observed_values.max(axis=0)
        scores = {}
        for label, action in references.items():
            if action not in own:
                continue
            i = own.index(action)
            values = observed_values[i]
            regret = best_values - values
            worst_covered = searched_values[i].min()
            scores[label] = {
                "value_range": [float(values.min()), float(values.max())],
                "alternative_regret_range": [float(regret.min()), float(regret.max())],
                "worst_searched_reply_value": float(worst_covered),
                "omission_loss_range": (
                    [float(worst_covered - values.max()), float(worst_covered - values.min())]
                    if omitted
                    else None
                ),
            }
        raw = references["raw"]
        top = references["search"]
        delta = (
            observed_values[own.index(top)] - observed_values[own.index(raw)]
            if raw in own and top in own
            else None
        )
        output.append(
            {
                "world": index,
                "weight": world.weight,
                "omitted": omitted,
                "reply_variants": observed,
                "own_alternatives": own,
                "scores": scores,
                "search_minus_raw_range": [float(delta.min()), float(delta.max())]
                if delta is not None
                else None,
            }
        )
    return output, dict(exclusions)


def live_trace(trace, decision):
    sequence = decision["decision_sequence"]
    if sequence < len(trace):
        item = trace[sequence]
        if item.get("turn") == decision["turn"] and item.get("chosen_order") == decision.get(
            "chosen_order"
        ):
            return {
                "status": "matched",
                "clock": item.get("notes", {}).get("clock"),
                "fallback_used": item.get("fallback_used"),
            }
    return {"status": "unmatched"}


def analyze_decision(
    player, channel, battle, decision, rebuilt, evidence, trace, policy, space, args
):
    output = {"live_trace": live_trace(trace, decision)}
    boundary_fields = (
        "turn",
        "phase",
        "request_sequence",
        "observation_cutoff",
        "state_sha256",
        "legal_actions_sha256",
    )
    changed = [field for field in boundary_fields if rebuilt.get(field) != decision.get(field)]
    output["replay_verification"] = {
        "changed_fields": changed,
        "state_fields_changed": [
            key
            for key in sorted(decision["state"].keys() | rebuilt["state"].keys())
            if canonical_json(rebuilt["state"].get(key))
            != canonical_json(decision["state"].get(key))
        ],
        "recorded_belief_hash_matches": decision["belief_sha256"] == rebuilt["belief_sha256"],
    }
    if changed:
        return {**output, "status": "excluded", "reason": "reconstructed_input_mismatch"}
    if any(hasattr(battle, key) for key in ("_vgc_direct_root", "_vgc_direct_side")):
        raise ValueError("replayed battle unexpectedly has a private simulator root")

    team = player._own_packed_team
    bind_own_team(team)
    seed = args.seed
    legal = enumerate_joint_orders(battle)
    result, audit, built, worlds, elapsed = reproduce_search(
        battle, team, policy, player._memory_for(battle), args, seed
    )
    output["raw"] = raw_policy_pick(channel, policy, space, battle, legal)
    top = result.actions[int(np.argmax(result.probabilities))]
    slot_moves = audit.get("root_slot_moves")
    team_species = audit.get("root_team_species")
    top_order = search.match_pikapro_choice_to_order(
        top,
        battle,
        legal,
        slot_moves=slot_moves,
        team_species=team_species,
    )
    output["played_wire"] = decision.get("chosen_order_wire")
    output["search"] = {
        "value": result.value,
        "elapsed_ms": elapsed,
        "exploitability": result.exploitability,
        "top_wire": choice_wire_message(top_order) if top_order is not None else None,
        "top_probability": max(result.probabilities),
        "actions": [
            {
                "wire": wire,
                "plan": wire_signature(wire, slot_moves or [], team_species or []),
                "probability": probability,
            }
            for wire, probability in zip(result.actions, result.probabilities, strict=True)
        ],
        "sampled_worlds": len(built),
        "searched_worlds": len(worlds),
    }
    if not worlds:
        return {**output, "status": "excluded", "reason": "search_did_not_run_solver"}

    # Read later public evidence only after both independent policy decisions finish.
    records, markers, label_audit, parse_error = evidence
    observed_record = records.get(markers[decision["observation_cutoff"]])
    if observed_record is None or observed_record["turn"] != decision["turn"]:
        return {
            **output,
            "status": "ok",
            "observed_components": None,
            "observation_exclusion": parse_error or "no_same_turn_public_evidence",
        }
    components = observed_components(observed_record, label_audit)
    output["observed_components"] = components
    output["coverage"], contexts = coverage(built, worlds, components)
    if not args.coverage_only:
        start = perf_counter()
        output["counterfactuals"], output["counterfactual_exclusions"] = counterfactuals(
            contexts,
            result,
            battle,
            legal,
            output["raw"].get("wire"),
            output["played_wire"],
            policy,
            space,
            args,
            seed,
        )
        output["counterfactual_elapsed_ms"] = milliseconds(start)
    return {**output, "status": "ok"}


def audit_game(bundle, trace, pending, policy, args, emit):
    """Replay once, write each decision after its callback, and stop at the last cutoff."""
    if (
        bundle.get("open_team_sheets") != "reject"
        or bundle.get("player_side") not in ("p1", "p2")
        or any(m[:2] in (["", "showteam"], ["", "split"]) for m in bundle["messages"])
    ):
        for row in pending.values():
            emit({**row, "status": "excluded", "reason": "unverified_closed_sheet_boundary"})
        return

    evidence = protocol_evidence(bundle)
    ending = evidence[2]["ending"]
    parsed_win = evidence[2]["winner"] == bundle["player_side"] if evidence[2]["winner"] else None
    decisions = bundle["decisions"]
    final_move_cutoff = {}
    for decision in decisions:
        if decision["phase"] == "move":
            final_move_cutoff[decision["turn"]] = decision["observation_cutoff"]
    todo = {}
    for sequence, row in pending.items():
        row.update({"ending": ending, "public_log_won": parsed_win})
        decision = decisions[sequence]
        # Request retries on the same turn have no independent public outcome.
        if decision["observation_cutoff"] != final_move_cutoff.get(decision["turn"]):
            emit({**row, "status": "excluded", "reason": "superseded_move_request"})
            continue
        todo[decision["observation_cutoff"]] = sequence
    if not todo:
        return

    # The player only needs its own selected preview, the recorded config and a public
    # protocol prefix. Do not give its parser labels, later own orders or a winner.
    replay_bundle = {
        key: bundle[key]
        for key in (
            "schema",
            "own_packed_team",
            "battle_tag",
            "player_username",
            "open_team_sheets",
            "policy_config",
        )
    }
    replay_bundle["decisions"] = [
        {"chosen_order": decision["chosen_order"]} if decision["phase"] == "team_preview" else {}
        for decision in decisions
    ]
    player, tag = _replay_player(replay_bundle)
    player.config = replace(player.config, capture_unknown_species=False)
    player._guarded = lambda battle, kind, decide, fallback: decide()
    channel = pikapro.rl.ChannelSession(
        "championsvgc",
        observation="rich",
        masks="factored",
        team=bundle["own_packed_team"],
        username=bundle["player_username"],
    )
    space = pikapro.ActionSpace("championsvgc")

    def observe(_tag, message):
        if len(message) > 1:
            channel.feed_many(["|" + "|".join(message[1:])])

    # One callback per cutoff. Writes occur outside the live player's exception wrapper
    # so failed analyses cannot silently look like random-move audit observations.
    buffered = []

    def decide(battle):
        rebuilt = player._decision_replay_recorder._stream(tag).decisions[-1]
        sequence = todo.pop(rebuilt["observation_cutoff"], None)
        if sequence is not None:
            row = pending[sequence]
            try:
                output = analyze_decision(
                    player,
                    channel,
                    battle,
                    decisions[sequence],
                    rebuilt,
                    evidence,
                    trace,
                    policy,
                    space,
                    args,
                )
            except Exception as exc:  # One failed decision must not discard the full batch.
                output = {"status": "error", "reason": f"{type(exc).__name__}: {exc}"}
            buffered.append({**row, **output})
        return player.choose_random_move(battle)

    async def replay():
        room = [f">{tag}"]
        cutoff = max(todo)
        for message in bundle["messages"][:cutoff]:
            await player._handle_battle_message([room, [str(part) for part in message]])
            while buffered:
                emit(buffered.pop())
        if tag not in player._battles:
            raise ValueError("player-side replay did not create a battle")

    player._observe_raw_protocol_line = observe
    player.decide = decide
    asyncio.run(replay())
    for sequence in todo.values():
        emit({**pending[sequence], "status": "error", "reason": "decision_callback_not_reached"})


def timing_stats(data):
    values = [value for value in data if value is not None]
    if not values:
        return None
    return {
        "n": len(values),
        "median_ms": float(np.median(values)),
        "p95_ms": float(np.percentile(values, 95)),
    }


def calibration(pairs):
    if not pairs:
        return None
    bins = [[] for _ in range(10)]
    for probability, outcome in pairs:
        bins[min(int(probability * 10), 9)].append((probability, outcome))
    return {
        "n": len(pairs),
        "brier": float(np.mean([(p - y) ** 2 for p, y in pairs])),
        "bins": [
            {
                "range_start": i / 10,
                "n": len(items),
                "mean_prediction": float(np.mean([p for p, _ in items])),
                "win_rate": float(np.mean([y for _, y in items])),
            }
            for i, items in enumerate(bins)
            if items
        ],
    }


def summarize(rows, threshold):
    usable = [row for row in rows if row["status"] == "ok"]
    stats = {key: Counter() for key in ("component", "exact_move", "joint")}
    omissions = Counter()
    regret = []
    paired_values = []
    comparison_exclusions = Counter()
    hints = []
    for row in usable:
        components = row["observed_components"] or []
        comparison_exclusions.update(row.get("counterfactual_exclusions", {}))
        for component in components:
            if component["kind"] == "unknown":
                stats["component"]["unknown_slots"] += 1
        for world in row.get("coverage", ()):
            if not world["used_in_search"]:
                stats["joint"]["sampled_but_filtered_worlds"] += 1
                continue
            for part in world["slots"]:
                if part is None:
                    continue
                group = stats["component"]
                group["labeled_slot_worlds"] += 1
                group["legal"] += part["legal_variants"] > 0
                group["in_columns"] += part["searched_variants"] > 0
                if part["move_in_request"] is not None:
                    stats["exact_move"]["labeled_move_worlds"] += 1
                    stats["exact_move"]["in_request"] += part["move_in_request"]
            joint = world["joint"]
            if joint is not None:
                stats["joint"]["labeled_worlds"] += 1
                stats["joint"]["legal"] += joint["legal_variants"] > 0
                stats["joint"]["in_columns"] += joint["searched_variants"] > 0
        for item in row.get("counterfactuals", ()):
            if item["search_minus_raw_range"] is not None:
                paired_values.append(item["search_minus_raw_range"])
            if (score := item["scores"].get("search")) is None:
                continue
            loss = score["omission_loss_range"]
            omissions["eligible_worlds"] += 1
            regret.append(score["alternative_regret_range"])
            if loss is not None:
                omissions["omitted_joint_plan_worlds"] += 1
                omissions["dangerous_all_compatible_targets"] += loss[0] >= threshold
                omissions["dangerous_some_compatible_targets"] += loss[1] >= threshold
                if loss[0] >= threshold:
                    hints.append(
                        {
                            "battle_tag": row["battle_tag"],
                            "turn": row["turn"],
                            "session": row["session"],
                            "game": row["game"],
                            "loss_range": loss,
                            "world": item["world"],
                            "observed_components": components,
                        }
                    )
    eligible = [
        row
        for row in usable
        if row.get("ending") == "played_out"
        and isinstance(row.get("won"), bool)
        and row.get("public_log_won") == row["won"]
        and "value" in row["raw"]
    ]
    compared = [row for row in usable if row["search"]["top_wire"] and row["raw"].get("wire")]
    return {
        "decisions": len(rows),
        "games": len({row["battle_tag"] for row in rows}),
        "statuses": dict(Counter(row["status"] for row in rows)),
        "exclusions": dict(Counter(row.get("reason") for row in rows if row["status"] != "ok")),
        "coverage": stats,
        "counterfactual": {
            "danger_threshold_value_units": threshold,
            **dict(omissions),
            "exclusions": dict(comparison_exclusions),
            "mean_search_alternative_regret_bounds": np.mean(regret, axis=0).tolist()
            if regret
            else None,
            "paired_search_minus_raw_worlds": len(paired_values),
            "mean_search_minus_raw_bounds": np.mean(paired_values, axis=0).tolist()
            if paired_values
            else None,
            "highest_lower_bound_omissions": sorted(
                hints, key=lambda item: item["loss_range"][0], reverse=True
            )[:20],
        },
        "timing": {
            "live": timing_stats(
                (row.get("live_trace", {}).get("clock") or {}).get("elapsed_ms") for row in rows
            ),
            "rerun_search": timing_stats(row["search"]["elapsed_ms"] for row in usable),
            "rerun_raw": timing_stats(row["raw"].get("elapsed_ms") for row in usable),
            "counterfactual": timing_stats(row.get("counterfactual_elapsed_ms") for row in usable),
        },
        "same_paired_decisions_calibration": {
            name: calibration(
                [((row[name]["value"] + 1.0) / 2.0, float(row["won"])) for row in eligible]
            )
            for name in ("raw", "search")
        },
        "raw_versus_search": {
            "mapped_pairs": len(compared),
            "different_picks": sum(
                row["raw"]["wire"] != row["search"]["top_wire"] for row in compared
            ),
            "played_agrees_with_raw": sum(
                row["raw"]["wire"] == row["played_wire"] for row in compared
            ),
            "played_agrees_with_search_top": sum(
                row["search"]["top_wire"] == row["played_wire"] for row in compared
            ),
        },
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+", default=SESSIONS)
    parser.add_argument("--ladder-log", type=Path, default=REPO / "runs/ladder.jsonl")
    parser.add_argument("--checkpoint", type=Path, default=REPO / CHAMPION)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--game", type=int, nargs="+", help="1-based game number in each session")
    parser.add_argument("--turn", type=int, nargs="+")
    parser.add_argument("--outcome", choices=("all", "loss", "win"), default="all")
    parser.add_argument("--limit", type=int, help="maximum unfinished decisions in this invocation")
    parser.add_argument("--device", default="cpu", choices=("cpu", "mps", "cuda"))
    parser.add_argument("--torch-threads", type=int, default=1)
    parser.add_argument("--seed", type=int, default=1000)
    parser.add_argument("--worlds", type=int, default=10, choices=range(1, 17))
    parser.add_argument("--actions", type=int, default=8, choices=range(1, 9))
    parser.add_argument("--seeds", type=int, default=4)
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--rollout-turns", type=int, default=1, choices=(0, 1))
    parser.add_argument("--max-reply-variants", type=int, default=12)
    parser.add_argument("--danger-threshold", type=float, default=0.20)
    parser.add_argument("--coverage-only", action="store_true", help="skip counterfactual rollouts")
    args = parser.parse_args()
    if min(args.torch_threads, args.seeds, args.iterations, args.max_reply_variants) < 1:
        parser.error("torch threads, seeds, iterations and max reply variants must be positive")
    if args.seed < 0 or not 0.0 <= args.danger_threshold <= 2.0:
        parser.error("seed must be nonnegative and danger threshold must be within 0 to 2")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    torch.set_num_threads(args.torch_threads)
    checkpoint_hash = checkpoint_sha256(args.checkpoint)
    setting_keys = (
        "device",
        "torch_threads",
        "seed",
        "worlds",
        "actions",
        "seeds",
        "iterations",
        "rollout_turns",
        "max_reply_variants",
        "coverage_only",
    )
    header = {
        "schema": SCHEMA,
        "record": "settings",
        "source": source_identity(),
        "checkpoint": str(args.checkpoint.resolve()),
        "checkpoint_sha256": checkpoint_hash,
        "ladder_log": str(args.ladder_log.resolve()),
        "settings": {key: getattr(args, key) for key in setting_keys},
    }
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("a+", encoding="utf-8") as journal:
        fcntl.flock(journal, fcntl.LOCK_EX | fcntl.LOCK_NB)
        existing = read_journal(journal, header)
        policy = None
        remaining = args.limit
        unreadable = []

        def persist(row):
            append_record(journal, row)
            existing[decision_key(row)] = row
            print(
                f"{row['session']} game {row['game']} turn {row['turn']}: {row['status']}",
                file=sys.stderr,
                flush=True,
            )

        for game, index in select_games(args):
            if remaining == 0:
                break
            try:
                bundle = read_json(game["state_replay_path"])
            except (OSError, KeyError, ValueError) as exc:
                unreadable.append({"battle_tag": game["battle_tag"], "error": str(exc)})
                continue
            if game["battle_tag"] != bundle["battle_tag"]:
                raise ValueError(f"wrong state replay for {game['battle_tag']}")
            pending = {}
            for sequence, decision in enumerate(bundle["decisions"]):
                if decision["phase"] != "move" or (args.turn and decision["turn"] not in args.turn):
                    continue
                previous = existing.get((game["battle_tag"], sequence))
                if previous and previous["status"] != "error":
                    continue
                pending[sequence] = {
                    "record": "decision",
                    "battle_tag": game["battle_tag"],
                    "game": index,
                    "session": game["session_id"],
                    "turn": decision["turn"],
                    "decision_sequence": sequence,
                    "won": game["won"],
                    "opponent_rating": game.get("opponent_rating"),
                    "live_checkpoint_matches": game.get("checkpoint_sha256") == checkpoint_hash,
                    "live_repository": bundle.get("repository"),
                    "live_showdown": bundle.get("showdown"),
                }
                if remaining is not None:
                    remaining -= 1
                    if remaining == 0:
                        break
            if not pending:
                continue
            if policy is None:
                policy = load_rust_policy(args.checkpoint, device=args.device)
            try:
                trace = read_json(game["trace_path"])
            except (OSError, KeyError, ValueError):
                trace = []
            audit_game(bundle, trace, pending, policy, args, persist)

    rows = list(existing.values())
    report = {
        "journal": str(args.out.resolve()),
        "unreadable_state_replays": unreadable,
        "overall": summarize(rows, args.danger_threshold),
        "by_outcome": {
            name: summarize([row for row in rows if row["won"] is won], args.danger_threshold)
            for name, won in (("win", True), ("loss", False))
        },
    }
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return int(bool(unreadable) or any(row["status"] == "error" for row in rows))


if __name__ == "__main__":
    raise SystemExit(main())
