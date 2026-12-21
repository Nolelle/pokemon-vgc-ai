"""Inspect the original matrix search's reply candidates on saved V5 C ladder prefixes.

Normal runs execute the original search through its joint candidate construction, then
stop at the first simulation batch. A fork spy records the candidates actually submitted
by that code, without modifying the policy or playing anything. Full runs are a matched
check against the untouched simulator and solver on a seeded switch/non-switch sample.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import random
from collections import Counter
from dataclasses import dataclass, field, replace
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pikapro
import torch

from offline import audit_ladder_decisions as audit
from offline.v5_ladder_analysis import locate
from vgc.battle_state_replay import _replay_player
from vgc.models import PolicyConfig
from vgc.rl import rust_search as search
from vgc.rl.context_order import ContextOrder
from vgc.rl.rust_policy import RICH_OBS_SIZE
from vgc.rl.v5_live import V5RustExactMirror, load_live_rust_policy
from vgc.team_scope import bind_own_team

WORLDS = 10
WIDTH = 8
SEED = 20261218


class RankingComplete(Exception):
    """Stop precisely where the matrix search would begin evaluating its branches."""


@dataclass
class World:
    root: object
    weight: float
    fetched: dict[str, float] = field(default_factory=dict)
    wide: dict[str, float] = field(default_factory=dict)
    selected: dict[str, None] = field(default_factory=dict)
    own: dict[str, None] = field(default_factory=dict)
    used: bool = False


class CaptureMirror(V5RustExactMirror):
    def __init__(self, team, history):
        super().__init__(
            team, PolicyConfig(exact_search_total_hypotheses=WORLDS),
            history_provider=lambda tag: history,
        )
        self.worlds = []
        self.pending = None

    def build(self, battle, hypothesis=None, *, memory=None):
        root = super().build(battle, hypothesis, memory=memory)
        world = World(root, float(hypothesis.weight))
        self.worlds.append(world)
        encode = root.encode_obs

        def observe(clone, side):
            obs = encode(clone, side)
            self.pending = (world, obs) if clone is root.battle and side == root.opp_side_idx else None
            return obs

        root.encode_obs = observe
        return root


class ForkSpy:
    """Represent only a root fork's submission interface, never a simulated position."""

    def __init__(self, world):
        self.world = world
        self.over = False
        self.turn = world.root.battle.turn
        world.used = True

    def request_kind(self, side):
        return self.world.root.battle.request_kind(side)

    def submit(self, side, wire):
        if side == self.world.root.opp_side_idx:
            self.world.selected.setdefault(wire)
        elif side == self.world.root.our_side_idx:
            self.world.own.setdefault(wire)
        else:
            raise ValueError("unknown submission side")


class RichView:
    """Evaluate V4 on the same sampled board and world as V5, sans history features."""

    def __init__(self, policy):
        self.policy = policy

    def top_joint_actions(self, obs, *args, **kwargs):
        return self.policy.top_joint_actions(obs[:RICH_OBS_SIZE], *args, **kwargs)


def capture_candidates(battle, team, policy, memory, history, *, wide=False, full=False):
    """Return roots, fetched pairs, actual eight-column replies and optional full result.

    Candidate generation is deterministic given the public prefix, model and settings.
    Simulation seeds do not enter ranking. The full path uses the nominal four draws.
    """
    mirror = CaptureMirror(team, history)
    original_rank = policy.top_joint_actions
    original_fork = pikapro.Battle.fork
    original_solver = search.search_sampled_worlds
    solved = {}

    def rank(obs, mask, min_switches, space, *, limit=8):
        tagged, mirror.pending = mirror.pending, None
        result = original_rank(obs, mask, min_switches, space, limit=limit)
        if tagged is None or tagged[1] is not obs:
            return result
        world, _ = tagged
        root = world.root
        side = root.opp_side_idx
        _, obs_to_req = search._switch_row_maps(root.battle, side, obs)
        legal = {str(choice) for choice in root.battle.legal_choices(side)}

        def decode(ranked):
            pairs, probs, _ = ranked
            result = {}
            for (a0, a1), prob in zip(pairs, probs, strict=True):
                wire = search._choice_str_from_slots(a0, a1, space, obs_to_req)
                if wire in legal:
                    result.setdefault(wire, float(prob))
            return result

        world.fetched = decode(result)
        if wide:
            size = space.slot_size
            bound = int(np.count_nonzero(mask[:size])) * int(np.count_nonzero(mask[size:2 * size]))
            world.wide = decode(original_rank(obs, mask, min_switches, space, limit=max(bound, limit)))
        return result

    def fork(root_battle, *args, **kwargs):
        world = next((w for w in mirror.worlds if w.root.battle is root_battle), None)
        if world is None:
            return original_fork(root_battle, *args, **kwargs)
        return ForkSpy(world)

    def stop(*_args, **_kwargs):
        raise RankingComplete

    def solver(public_observation, sampled, *args, **kwargs):
        result = original_solver(public_observation, sampled, *args, **kwargs)
        for world, columns, probabilities in zip(
            sampled, result.opponent_actions, result.opponent_probabilities, strict=True,
        ):
            solved[id(world.state)] = (columns, probabilities)
        for world in mirror.worlds:
            if id(world.root) in solved:
                columns, _ = solved[id(world.root)]
                world.used = True
                world.selected = dict.fromkeys(columns)
        return result

    start = perf_counter()
    result = None
    try:
        with patch.object(policy, "top_joint_actions", new=rank):
            if full:
                with patch.object(search, "search_sampled_worlds", new=solver):
                    result, _ = search.search_public_rust(
                        battle, team, policy, worlds=WORLDS, actions=WIDTH, seeds=4,
                        iterations=2000, seed=SEED, mirror=mirror, memory=memory,
                    )
            else:
                try:
                    with (
                        patch.object(pikapro.Battle, "fork", new=fork),
                        patch.object(search, "_batch_resolve_forced_switches", new=stop),
                    ):
                        search.search_public_rust(
                            battle, team, policy, worlds=WORLDS, actions=WIDTH, seeds=1,
                            iterations=2000, seed=SEED, mirror=mirror, memory=memory,
                        )
                except RankingComplete:
                    pass
    finally:
        mirror.close()
    return mirror.worlds, result, (perf_counter() - start) * 1000


def diversity_selection(wires, signatures, *, width=WIDTH):
    """Keep top two, then maximize new slot/action identity features, with prior rank ties."""
    features = {
        wire: {(slot, sig[0], sig[1], sig[3] if sig[0] == "move" else None)
               for slot, sig in enumerate(signatures[wire]) if sig[0] in {"move", "switch"}}
        for wire in wires
    }
    chosen = list(wires[:min(width, 2)])
    covered = set().union(*(features[w] for w in chosen))
    available = [wire for wire in wires if wire not in chosen]
    while available and len(chosen) < width:
        wire = max(available, key=lambda w: len(features[w] - covered))
        available.remove(wire)
        chosen.append(wire)
        covered.update(features[wire])
    return chosen


def world_rows(worlds, components, *, wide=False):
    output = []
    for world in worlds:
        root, side = world.root, world.root.opp_side_idx
        state = root.battle
        kind = state.request_kind(side)
        if kind == "wait":
            legal = ["<wait>"]
        else:
            legal = list(map(str, state.legal_choices(side)))
        moves, species = search._extract_rust_request_meta(state.request(side))
        signatures = {wire: audit.wire_signature(wire, moves, species) for wire in legal}
        stages = {"legal": legal, "fetched": list(world.fetched), "selected": list(world.selected)}
        if wide:
            stages["wide"] = list(world.wide)
            stages["diverse24"] = diversity_selection(stages["fetched"], signatures)
            stages["diverse_full"] = diversity_selection(stages["wide"], signatures)

        def hits(slots):
            return {
                key: sum(all(audit.matches(components[slot], signatures[wire][slot]) for slot in slots)
                         for wire in choices)
                for key, choices in stages.items()
            }

        slots = [
            hits((slot,)) if component["kind"] != "unknown" else None
            for slot, component in enumerate(components)
        ]
        joint = hits((0, 1)) if all(p["kind"] != "unknown" for p in components) else None
        output.append({
            "used": world.used, "weight": world.weight, "kind": kind,
            "counts": {key: len(choices) for key, choices in stages.items()},
            "slots": slots, "joint": joint,
            "move_in_request": [audit.move_present(p, i, moves) if p["kind"] == "move" else None
                                for i, p in enumerate(components)],
            "switch_species_present": [
                search._base_species_id(p["id"]) in {search._base_species_id(s) for s in species}
                if p["kind"] == "switch" else None for p in components
            ],
            "selected": [list(signatures[wire]) for wire in world.selected],
            "fetched": [list(signatures[wire]) for wire in world.fetched],
            "selected_wires": list(world.selected), "own_wires": list(world.own),
            "fetched_probabilities": list(world.fetched.values()),
        })
    return output


def replay_game(bundle, trace, model, *, sample=None, v4=None, wide_scan=False):
    """Replay sequentially up to each saved decision. Labels are joined after ranking."""
    if (
        bundle["open_team_sheets"] != "reject"
        or bundle["player_side"] not in {"p1", "p2"}
        or any(m[:2] in (["", "showteam"], ["", "split"]) for m in bundle["messages"])
    ):
        raise ValueError("unverified private-information boundary")
    team = bundle["own_packed_team"]
    decisions = bundle["decisions"]
    latest = {d["turn"]: i for i, d in enumerate(decisions) if d["phase"] == "move"}
    pending = {}
    output = []
    for i, decision in enumerate(decisions):
        if decision["phase"] != "move" or (sample is not None and i not in sample):
            continue
        row = {"battle_tag": bundle["battle_tag"], "decision_sequence": i, "turn": decision["turn"]}
        recorded = audit.live_trace(trace, decision)
        notes = trace[i].get("notes", {})
        rust = notes.get("rust_decision", {})
        if latest[decision["turn"]] != i:
            output.append({**row, "status": "excluded", "reason": "superseded_move_request"})
        elif recorded["status"] != "matched" or rust.get("mode") != "rust-search":
            output.append({**row, "status": "excluded", "reason": "no_live_search"})
        elif rust.get("budget_trimmed"):
            output.append({**row, "status": "excluded", "reason": "unknown_trimmed_budget"})
        else:
            pending[decision["observation_cutoff"]] = (i, row)
    if not pending:
        return output

    # Pass only the pre-request config and earlier team selection into the replay
    # player. Neither outcome labels nor later orders influence the rebuild.
    player_payload = {key: bundle[key] for key in (
        "schema", "own_packed_team", "battle_tag", "player_username", "open_team_sheets", "policy_config",
    )}
    player_payload["decisions"] = [
        {"chosen_order": d["chosen_order"]} if d["phase"] == "team_preview" else {}
        for d in decisions
    ]
    player, tag = _replay_player(player_payload)
    player.config = replace(player.config, capture_unknown_species=False)
    player._guarded = lambda battle, kind, decide, fallback: decide()
    history = ContextOrder()
    bind_own_team(team)
    evidence = audit.protocol_evidence(bundle)
    records, markers, label_audit, parse_error = evidence
    buffered = []

    def observe(_tag, message):
        if len(message) > 1:
            history.observe(["|" + "|".join(message[1:])])

    def decide(battle):
        rebuilt = player._decision_replay_recorder._stream(tag).decisions[-1]
        requested = pending.pop(rebuilt["observation_cutoff"], None)
        if requested is None:
            return player.choose_random_move(battle)
        i, row = requested
        expected = decisions[i]
        fields = ("turn", "phase", "request_sequence", "observation_cutoff", "state_sha256", "legal_actions_sha256")
        changed = [key for key in fields if expected[key] != rebuilt[key]]
        if changed:
            buffered.append({**row, "status": "excluded", "reason": "prefix_mismatch", "fields": changed})
            return player.choose_random_move(battle)
        if any(hasattr(battle, key) for key in ("_vgc_direct_root", "_vgc_direct_side")):
            raise ValueError("unexpected private simulator state")
        memory = player._memory_for(battle)
        try:
            compare = sample is not None or wide_scan
            worlds, _, elapsed = capture_candidates(battle, team, model, memory, history, wide=compare)
            if not any(world.used for world in worlds):
                buffered.append({**row, "status": "excluded", "reason": "no_candidate_batch"})
                return player.choose_random_move(battle)
            full_worlds = full_result = v4_worlds = None
            if sample is not None:
                full_worlds, full_result, full_elapsed = capture_candidates(
                    battle, team, model, memory, history, full=True,
                )
            if compare:
                v4_worlds, _, _ = capture_candidates(battle, team, RichView(v4), memory, history)

            # This is the first point at which any observed opponent execution is read.
            record = records.get(markers.get(expected["observation_cutoff"]))
            if record is None or record["turn"] != expected["turn"]:
                buffered.append({**row, "status": "excluded", "reason": parse_error or "no_public_label"})
                return player.choose_random_move(battle)
            components = audit.observed_components(record, label_audit)
            row.update(
                status="ok", components=components, worlds=world_rows(worlds, components, wide=compare),
                elapsed_ms=elapsed, belief_hash_matches=rebuilt["belief_sha256"] == expected["belief_sha256"],
            )
            if v4_worlds is not None:
                row["v4_worlds"] = world_rows(v4_worlds, components)
            if full_worlds is not None:
                row["full_worlds"] = world_rows(full_worlds, components)
                row["full_elapsed_ms"] = full_elapsed
                row["full_search_value"] = full_result.value if full_result is not None else None
                row["full_columns_match"] = [list(w.selected) for w in worlds if w.used] == [
                    list(w.selected) for w in full_worlds if w.used
                ]
            buffered.append(row)
        except Exception as exc:
            buffered.append({**row, "status": "error", "reason": f"{type(exc).__name__}: {exc}"})
        return player.choose_random_move(battle)

    async def replay():
        room = [f">{tag}"]
        for message in bundle["messages"][:max(pending)]:
            await player._handle_battle_message([room, [str(part) for part in message]])
            output.extend(buffered)
            buffered.clear()

    player._observe_raw_protocol_line = observe
    player.decide = decide
    asyncio.run(replay())
    for _, row in pending.values():
        output.append({**row, "status": "error", "reason": "callback_not_reached"})
    return sorted(output, key=lambda row: row["decision_sequence"])


def select_sample(rows, size, seed):
    """Half observed switch turns, half other turns; at most one turn per game."""
    rng = random.Random(seed)
    selected = {}
    for switch in (True, False):
        candidates = [r for r in rows if r["status"] == "ok" and
                      any(p["kind"] == "switch" for p in r["components"]) == switch]
        rng.shuffle(candidates)
        count = 0
        for row in candidates:
            tag = row["battle_tag"]
            if tag not in selected:
                selected[tag] = row["decision_sequence"]
                count += 1
                if count == size // 2:
                    break
        if count != size // 2:
            raise ValueError("insufficient distinct games for matched sample")
    return selected


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder-log", type=Path, default=Path("runs/ladder-v5c-ab/ladder.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/v5_reply_study"))
    parser.add_argument("--limit-games", type=int)
    parser.add_argument("--sample", type=int, help="even number of full kernel verification turns")
    parser.add_argument("--wide-scan", action="store_true", help="compare wider and diverse replies without rollouts")
    args = parser.parse_args()
    if args.sample is not None and (args.sample < 2 or args.sample % 2):
        parser.error("--sample must be positive and even")
    if args.sample is not None and args.wide_scan:
        parser.error("choose --sample or --wide-scan")
    torch.set_num_threads(1)
    records = [json.loads(line) for line in args.ladder_log.read_text().splitlines()]
    games = [g for g in records if g["policy"] == "rust-search" and g.get("policy_arch") == "v5"]
    if len(games) != 100 or len({g["battle_tag"] for g in games}) != len(games):
        raise ValueError("expected 100 unique arm C games")
    if args.limit_games is not None:
        games = games[:args.limit_games]
    checkpoint = Path(games[0]["checkpoint_path"])
    if {g["checkpoint_sha256"] for g in games} != {audit.checkpoint_sha256(checkpoint)}:
        raise ValueError("V5 checkpoint identity mismatch")
    model = load_live_rust_policy(checkpoint, device="cpu")
    args.out.mkdir(parents=True, exist_ok=True)
    sample = None
    v4 = None
    if args.sample:
        ordinary = [json.loads(line) for line in (args.out / "rows.jsonl").read_text().splitlines()]
        sample = select_sample(ordinary, args.sample, SEED)
        (args.out / "sample.json").write_text(json.dumps(sample, indent=2) + "\n")
        games = [g for g in games if g["battle_tag"] in sample]
    if sample is not None or args.wide_scan:
        v4_game = next(g for g in records if g["policy"] == "rust-search" and not g.get("policy_arch"))
        path = Path(v4_game["checkpoint_path"])
        if audit.checkpoint_sha256(path) != v4_game["checkpoint_sha256"]:
            raise ValueError("V4 checkpoint identity mismatch")
        v4 = load_live_rust_policy(path, device="cpu")
    filename = "sample_rows.jsonl" if sample is not None else "wide_rows.jsonl" if args.wide_scan else "rows.jsonl"
    path = args.out / filename
    done = set()
    if path.exists():
        done = {json.loads(line)["battle_tag"] for line in path.read_text().splitlines()}
    with path.open("a") as handle:
        for number, game in enumerate(games, start=1):
            tag = game["battle_tag"]
            if tag in done:
                continue
            bundle = audit.read_json(locate(args.ladder_log, game["state_replay_path"]))
            trace = audit.read_json(locate(args.ladder_log, game["trace_path"]))
            result = replay_game(bundle, trace, model, sample={sample[tag]} if sample is not None else None,
                                 v4=v4, wide_scan=args.wide_scan)
            for row in result:
                handle.write(json.dumps({**row, "won": game["won"]}, allow_nan=False) + "\n")
            handle.flush()
            print(f"{number}/{len(games)} {tag}: {dict(Counter(r['status'] for r in result))}", flush=True)


if __name__ == "__main__":
    main()
