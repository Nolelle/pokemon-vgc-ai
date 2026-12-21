"""Rebuild raw policy choices and mapped search overrides from saved public requests."""

from __future__ import annotations

import argparse
import asyncio
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path

import pikapro
import pikapro.rl
import torch

from offline import audit_ladder_decisions as audit
from vgc.actions import choice_wire_message, enumerate_joint_orders
from vgc.battle_state_replay import _replay_player
from vgc.rl import rust_search as search
from vgc.rl.context_order import ContextOrder
from vgc.rl.live_mirror import mirror_side
from vgc.rl.v5_live import load_live_rust_policy
from vgc.team_scope import bind_own_team

LOG = Path("runs/ladder-v5-coverage/ladder.jsonl")
OUT = Path("runs/v5_diagnose_regret")
ARMS = ("reply8", "reply24")


def games():
    rows = [json.loads(line) for line in LOG.read_text().splitlines()]
    if len(rows) != 200 or len({g["battle_tag"] for g in rows}) != 200:
        raise ValueError("expected 200 completed games")
    return rows


def arm(game):
    return Path(game["trace_path"]).parent.parent.name


def replay(bundle, traces, model, requested, analyze):
    if bundle["open_team_sheets"] != "reject" or any(
        m[:2] in (["", "showteam"], ["", "split"]) for m in bundle["messages"]
    ):
        raise ValueError("private-information boundary")
    team = bundle["own_packed_team"]
    decisions = bundle["decisions"]
    pending = {decisions[i]["observation_cutoff"]: i for i in requested}
    payload = {key: bundle[key] for key in ("schema", "own_packed_team", "battle_tag",
                                           "player_username", "open_team_sheets", "policy_config")}
    payload["decisions"] = [{"chosen_order": d["chosen_order"]} if d["phase"] == "team_preview"
                            else {} for d in decisions]
    player, tag = _replay_player(payload)
    player.config = replace(player.config, capture_unknown_species=False)
    player._guarded = lambda battle, kind, decide, fallback: decide()
    history = ContextOrder()
    channel = pikapro.rl.ChannelSession("championsvgc", observation="rich", masks="factored",
                                       team=team, username=bundle["player_username"])
    space = pikapro.ActionSpace("championsvgc")
    bind_own_team(team)
    output = []

    def observe(_tag, message):
        if len(message) > 1:
            line = "|" + "|".join(message[1:])
            channel.feed_many([line])
            history.observe([line])

    def decide(battle):
        rebuilt = player._decision_replay_recorder._stream(tag).decisions[-1]
        i = pending.pop(rebuilt["observation_cutoff"], None)
        if i is None:
            return player.choose_random_move(battle)
        expected = decisions[i]
        row = {"battle_tag": tag, "decision_sequence": i, "turn": expected["turn"],
               "phase": expected["phase"]}
        fields = ("turn", "phase", "request_sequence", "observation_cutoff", "state_sha256",
                  "legal_actions_sha256", "belief_sha256")
        try:
            if any(rebuilt[key] != expected[key] for key in fields):
                raise ValueError("public state or legal-action fingerprint mismatch")
            if audit.live_trace(traces, expected)["status"] != "matched":
                raise ValueError("live trace mismatch")
            if any(hasattr(battle, key) for key in ("_vgc_direct_root", "_vgc_direct_side")):
                raise ValueError("unexpected simulator root")
            raw = raw_choice(battle, channel, space, history, model)
            result = analyze(battle, player._memory_for(battle), history, raw, i, expected)
            output.append(dict(row, status="ok", **result))
        except Exception as exc:
            output.append(dict(row, status="error", reason=f"{type(exc).__name__}: {exc}"))
        return player.choose_random_move(battle)

    async def run():
        room = [f">{tag}"]
        for message in bundle["messages"][:max(pending)]:
            await player._handle_battle_message([room, [str(p) for p in message]])

    if pending:
        player._observe_raw_protocol_line = observe
        player.decide = decide
        asyncio.run(run())
    output.extend({"battle_tag": tag, "decision_sequence": i, "status": "error",
                   "reason": "missing callback"} for i in pending.values())
    return output


def raw_choice(battle, channel, space, history, model):
    if not channel.needs_action:
        raise ValueError("missing raw request")
    side = 0 if mirror_side(battle) == "p1" else 1
    obs = history.encode(channel.obs, side)
    pairs, probabilities, _ = model.top_joint_actions(
        obs, channel.mask, channel.min_switches, space, limit=4)
    single, _, _ = model.top_joint_actions(obs, channel.mask, channel.min_switches, space, limit=1)
    if not pairs or single[0] != pairs[0]:
        raise ValueError("raw top-one changed with ranking limit")
    wire = str(channel.choice(list(pairs[0])))
    legal = enumerate_joint_orders(battle)
    matched = search.match_pikapro_choice_to_order(wire, battle, legal)
    if matched is None:
        raise ValueError("raw choice did not map to legal Showdown request")
    return {"raw_wire": wire, "raw_mapped": choice_wire_message(matched),
            "raw_order": matched, "raw_prob_top4": float(probabilities[0]), "legal": legal}


def phase(turn, kind):
    if kind != "move":
        return kind
    return "early" if turn <= 2 else "mid" if turn <= 5 else "late"


def census_game(game, model):
    bundle = audit.read_json(Path(game["state_replay_path"]))
    traces = audit.read_json(Path(game["trace_path"]))
    decisions = bundle["decisions"]
    records, markers, label_audit, _ = audit.protocol_evidence(bundle)
    latest = {d["turn"]: i for i, d in enumerate(decisions) if d["phase"] == "move"}
    requested = [i for i, d in enumerate(decisions) if d["phase"] != "team_preview"]

    def analyze(battle, memory, history, raw, i, decision):
        note = traces[i]["notes"]["rust_decision"]
        executed = decision["chosen_order_wire"]
        if not any(choice_wire_message(order) == executed for order in raw["legal"]):
            raise ValueError("actual choice absent from legal request")
        overridden = raw["raw_mapped"] != executed
        label = records.get(markers.get(decision["observation_cutoff"]))
        components = audit.observed_components(label, label_audit) if (
            decision["phase"] == "move" and latest[decision["turn"]] == i and label is not None) else None
        return {
            "arm": arm(game), "won": game["won"], "phase_bin": phase(decision["turn"], decision["phase"]),
            "raw_wire": raw["raw_wire"], "raw_mapped": raw["raw_mapped"],
            "played_wire": note["chosen_wire"], "played_mapped": executed,
            "mapped_override": overridden, "trace_override": note["search_overrode_policy"],
            "wire_override": raw["raw_wire"] != note["chosen_wire"],
            "raw_prob_top4": raw["raw_prob_top4"],
            "components": components, "joint_known": components is not None and all(c["kind"] != "unknown" for c in components),
            "search_seed": note["search_seed"], "budget_trimmed": note["budget_trimmed"],
        }

    return replay(bundle, traces, model, requested, analyze)


def run(shard):
    torch.set_num_threads(1)
    rows = games()[shard::2]
    checkpoint = Path(rows[0]["checkpoint_path"])
    if {g["checkpoint_sha256"] for g in rows} != {audit.checkpoint_sha256(checkpoint)}:
        raise ValueError("checkpoint mismatch")
    model = load_live_rust_policy(checkpoint, device="cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    path = OUT / f"census_{shard}.jsonl"
    done = {r["battle_tag"] for r in map(json.loads, path.read_text().splitlines())} if path.exists() else set()
    with path.open("a") as stream:
        for i, game in enumerate(rows):
            if game["battle_tag"] in done:
                continue
            result = census_game(game, model)
            for row in result:
                stream.write(json.dumps(dict(row, arm=arm(game)), allow_nan=False) + "\n")
            stream.flush()
            print(shard, i+1, len(rows), game["battle_tag"], Counter(r["status"] for r in result), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    run(p.parse_args().shard)
