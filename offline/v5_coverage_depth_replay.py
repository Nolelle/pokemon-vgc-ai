"""Rebuild a stratified sample of depth decisions from public prefixes alone."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np
import pikapro
import torch

from offline import audit_ladder_decisions as audit
from offline import v5_coverage_depth as census
from offline.v5_reply_study import CaptureMirror, capture_candidates, world_rows
from vgc.battle_state_replay import _replay_player
from vgc.rl import rust_search as search
from vgc.rl import selective_search
from vgc.rl.context_order import ContextOrder
from vgc.rl.v5_live import load_live_rust_policy
from vgc.team_scope import bind_own_team

OUT = census.OUT
SAMPLE_SEED = 81262026
PER_PHASE = 12


def plan():
    rows = json.loads((OUT / "census.json").read_text())
    rng = np.random.default_rng(SAMPLE_SEED)
    selected = []
    for phase in ("turn1", "turn2-5", "turn6+"):
        for changed in (True, False):
            eligible = [r for r in rows if r["normal_eligible"] and r["phase"] == phase
                        and r["changed"] is changed]
            chosen = rng.choice(len(eligible), PER_PHASE, replace=False)
            selected.extend(eligible[i] for i in chosen)
    return sorted(selected, key=lambda r: (r["battle_tag"], r["decision_sequence"]))


def solver_capture(snapshots, original):
    def solve(observation, sampled, select, evaluate, **kwargs):
        result = original(observation, sampled, select, evaluate, **kwargs)
        rows = []
        for i, (world, columns, probabilities) in enumerate(zip(
                sampled, result.opponent_actions, result.opponent_probabilities, strict=True)):
            matrix = np.array(evaluate(world.state, result.actions, columns))
            prior = np.array(kwargs["opponent_priors"](world.opponent_observation, columns))
            prior = prior / prior.sum()
            rows.append(dict(root=world.state, weight=float(world.weight), matrix=matrix,
                             columns=list(columns), strategy=list(probabilities), prior=prior.tolist(),
                             index=i))
        snapshots.append((result, rows))
        return result
    return solve


def full_search(battle, team, model, memory, history, note, row):
    mirror = CaptureMirror(team, history)
    snapshots = []
    original = search.search_sampled_worlds
    start = perf_counter()
    try:
        with (patch.object(search, "search_sampled_worlds", new=solver_capture(snapshots, original)),
              patch.object(selective_search, "search_sampled_worlds",
                           new=solver_capture(snapshots, original))):
            final, result_audit = search.search_public_rust(
                battle, team, model, worlds=10, actions=8, seeds=4, iterations=2000,
                seed=row["seed"], mirror=mirror, memory=memory,
                selective_blend=True, retain_blend_filter=True, min_prior_prob=.01,
            )
        if len(snapshots) != 2 or not result_audit["selective_blend"]["applied"]:
            raise ValueError("complete shallow and depth matrices required")
        shallow, shallow_rows = snapshots[0]
        deep, deep_rows = snapshots[1]
        if final is not deep:
            raise ValueError("unexpected additional solver")
        reconstructed_shallow, _ = census.choose(shallow.actions, shallow.probabilities,
                                                 row["selection_state"])
        reconstructed_depth, _ = census.choose(deep.actions, deep.probabilities, row["selection_state"])
        # compare the actual live competing rows against the same skimmed opponent
        # distribution (shallow equilibrium strategy and prior) in both root matrices.
        comparisons = []
        observed = []
        coverage_worlds = []
        for sd, dd in zip(shallow_rows, deep_rows, strict=True):
            root = sd["root"]
            if root is not dd["root"] or sd["columns"] != dd["columns"]:
                raise ValueError("candidate worlds or replies changed across depth")
            coverage_worlds.append(audit.SearchedWorld(
                root, sd["weight"], tuple(sd["columns"]), tuple(sd["strategy"])))
            if all(wire in shallow.actions and wire in deep.actions
                   for wire in (row["shallow_wire"], row["depth_wire"])):
                a, b = (row["shallow_wire"], row["depth_wire"])
                ctl = .5 * (np.asarray(sd["prior"]) + np.asarray(sd["strategy"]))
                diff_s = sd["matrix"][shallow.actions.index(b)] - sd["matrix"][shallow.actions.index(a)]
                diff_d = dd["matrix"][deep.actions.index(b)] - dd["matrix"][deep.actions.index(a)]
                comparisons.append({"weight": sd["weight"], "shallow_advantage": float(diff_s @ ctl),
                                    "blended_advantage": float(diff_d @ ctl)})
        built = [(w.root, w.weight) for w in mirror.worlds]
        # Future execution labels enter only after completing both searches.
        coverage, contexts = audit.coverage(built, coverage_worlds, row["components"])
        if row["changed"]:
            seeds_rng = np.random.default_rng(row["seed"] + 933711)
            seeds = [tuple(map(int, seeds_rng.integers(0, 2**16, size=4))) for _ in range(4)]
            space = pikapro.ActionSpace("championsvgc")
            for _, ww, wires, omitted in contexts:
                root = ww.root
                our = [row["shallow_wire"], row["depth_wire"]]
                legal = {str(w) for w in root.battle.legal_choices(root.our_side_idx)}
                if not set(our) <= legal or len(wires) > 8:
                    continue
                v = audit.rollout_values(root, our, wires, model, space, seeds, 1)
                z = audit.rollout_values(root, our, wires, model, space, seeds, 2)
                observed.append({"weight": ww.weight, "omitted": omitted, "variants": len(wires),
                                 "shallow_delta": (v[1]-v[0]).tolist(),
                                 "deep_delta": (z[1]-z[0]).tolist()})
        return {
            "coverage": coverage, "comparisons": comparisons, "observed_replay": observed,
            "shallow_actions_match": list(shallow.actions) == note["selective_blend"]["shallow_actions"],
            "depth_actions_match": list(deep.actions) == note["actions"],
            "shallow_draw_match": reconstructed_shallow == row["shallow_wire"],
            "depth_draw_match": reconstructed_depth == row["depth_wire"],
            "reconstructed_shallow": reconstructed_shallow, "reconstructed_depth": reconstructed_depth,
            "elapsed": perf_counter() - start,
        }
    finally:
        mirror.close()


def replay_game(bundle, trace, model, requested, *, full_changed=True):
    if bundle["open_team_sheets"] != "reject" or any(
            m[:2] in (["", "showteam"], ["", "split"]) for m in bundle["messages"]):
        raise ValueError("private-information boundary")
    team = bundle["own_packed_team"]
    decisions = bundle["decisions"]
    pending = {decisions[r["decision_sequence"]]["observation_cutoff"]: r for r in requested}
    payload = {key: bundle[key] for key in ("schema", "own_packed_team", "battle_tag",
                                           "player_username", "open_team_sheets", "policy_config")}
    payload["decisions"] = [{"chosen_order": d["chosen_order"]} if d["phase"] == "team_preview"
                            else {} for d in decisions]
    player, tag = _replay_player(payload)
    player.config = replace(player.config, capture_unknown_species=False)
    player._guarded = lambda battle, kind, decide, fallback: decide()
    history = ContextOrder()
    bind_own_team(team)
    output = []

    def observe(_tag, message):
        if len(message) > 1:
            history.observe(["|" + "|".join(message[1:])])

    def decide(battle):
        rebuilt = player._decision_replay_recorder._stream(tag).decisions[-1]
        row = pending.pop(rebuilt["observation_cutoff"], None)
        if row is None:
            return player.choose_random_move(battle)
        index = row["decision_sequence"]
        expected = decisions[index]
        fields = ("turn", "phase", "request_sequence", "observation_cutoff", "state_sha256",
                  "legal_actions_sha256")
        bad = [key for key in fields if rebuilt[key] != expected[key]]
        if bad:
            output.append(dict(row, status="excluded", reason="prefix_mismatch", fields=bad))
            return player.choose_random_move(battle)
        try:
            if any(hasattr(battle, key) for key in ("_vgc_direct_root", "_vgc_direct_side")):
                raise ValueError("unexpected simulator root")
            memory = player._memory_for(battle)
            if row["changed"] and full_changed:
                note = trace[index]["notes"]["rust_decision"]
                evidence = full_search(battle, team, model, memory, history, note, row)
            else:
                # Ranking is deterministic given public state and model. No RNG draws
                # influence the fetched/selected root reply candidates.
                worlds, _, ms = capture_candidates(battle, team, model, memory, history)
                evidence = {"fast_coverage": world_rows(worlds, row["components"]), "elapsed": ms / 1000}
                if not any(w.used for w in worlds):
                    raise ValueError("no candidate batch")
            output.append(dict(row, status="ok", belief_hash_match=rebuilt["belief_sha256"] == expected["belief_sha256"],
                               **evidence))
        except Exception as exc:
            output.append(dict(row, status="error", reason=f"{type(exc).__name__}: {exc}"))
        return player.choose_random_move(battle)

    async def replay():
        room = [f">{tag}"]
        for message in bundle["messages"][:max(pending)]:
            await player._handle_battle_message([room, [str(p) for p in message]])

    player._observe_raw_protocol_line = observe
    player.decide = decide
    asyncio.run(replay())
    output.extend(dict(row, status="error", reason="missing callback") for row in pending.values())
    return output


def run(shard, *, coverage_only=False):
    torch.set_num_threads(1)
    rows = ([r for r in json.loads((OUT / "census.json").read_text()) if r["normal_eligible"]]
            if coverage_only else plan())
    tag_requests = {}
    for row in rows:
        tag_requests.setdefault(row["battle_tag"], []).append(row)
    games = [g for g in census.games() if g["battle_tag"] in tag_requests]
    games = games[shard::2]
    checkpoint = Path(games[0]["checkpoint_path"])
    if {g["checkpoint_sha256"] for g in games} != {audit.checkpoint_sha256(checkpoint)}:
        raise ValueError("checkpoint mismatch")
    model = load_live_rust_policy(checkpoint, device="cpu")
    prefix = "coverage" if coverage_only else "replay"
    path = OUT / f"{prefix}_{shard}.jsonl"
    done = set()
    if path.exists():
        done = {r["battle_tag"] for r in map(json.loads, path.read_text().splitlines())}
    with path.open("a") as stream:
        for i, game in enumerate(games):
            tag = game["battle_tag"]
            if tag in done:
                continue
            bundle = audit.read_json(Path(game["state_replay_path"]))
            trace = audit.read_json(Path(game["trace_path"]))
            result = replay_game(bundle, trace, model, tag_requests[tag], full_changed=not coverage_only)
            for row in result:
                stream.write(json.dumps(row, allow_nan=False) + "\n")
            stream.flush()
            print(shard, i + 1, len(games), tag, dict(Counter(r["status"] for r in result)), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--shard", type=int, choices=(0, 1), required=True)
    parser.add_argument("--coverage-only", action="store_true")
    args = parser.parse_args()
    run(args.shard, coverage_only=args.coverage_only)
