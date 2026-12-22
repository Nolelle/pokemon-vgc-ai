"""Reconstruct actual pre-solver opponent priors from held-out rated prefixes."""

from __future__ import annotations

import argparse
import asyncio
from dataclasses import replace
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline import audit_ladder_decisions as audit
from offline import v5_reply_study as study
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256
from selfplay.v5_teacher import digest, save_json
from vgc.battle_state_replay import _replay_player
from vgc.rl import rust_search as search
from vgc.rl.context_order import ContextOrder
from vgc.rl.v5_live import load_live_rust_policy
from vgc.team_scope import bind_own_team

OUT = Path("runs/v5_diagnose_priors")
TEST = Path("runs/ladder-v5-coverage/ladder.jsonl")
TRAIN = ("ladder-v5-search-ab", "ladder-v5-ablation")
BOUNDARY_FIELDS = (
    "turn",
    "phase",
    "request_sequence",
    "observation_cutoff",
    "state_sha256",
    "legal_actions_sha256",
    "belief_sha256",
)
FLOOR = 1e-9  # search_public_rust.opp_priors clamps every selected ranking probability.


def semantic(sig):
    """Keep execution-observable identity. Targets remain unknown in replay labels."""
    if sig[0] == "switch":
        return ("switch", search._base_species_id(sig[1]))
    if sig[0] == "move":
        return ("move", sig[1], bool(sig[3]))
    return (sig[0],)


def identity_pairs(signatures):
    return list(dict.fromkeys(tuple(semantic(s) for s in sig) for sig in signatures))


def priors(wires, fetched):
    """Exactly reproduce the solver's pre-normalization floor, then normalize per world."""
    if not fetched:
        return [1.0 / len(wires)] * len(wires)
    if not set(wires) <= fetched.keys():
        raise ValueError("Selected joint action absent from fetched legal policy pairs")
    p = np.array([max(float(fetched[wire]), FLOOR) for wire in wires])
    if not np.isfinite(p).all() or p.sum() <= 0:
        raise ValueError("Invalid opponent prior")
    return (p / p.sum()).tolist()


def capture(battle, team, model, memory, history, note):
    """Run production candidate generation, stopping before the first simulation rollout."""
    live = note["reply_audit"]
    width = live["opponent_width_effective"]
    original = search.search_public_rust

    def configured(*args, **kwargs):
        kwargs.update(
            worlds=live["effective_world_limit"],
            opponent_actions=width,
            opponent_diversity=live["opponent_diversity"],
            min_prior_prob=note["own_prior_cutoff"],
        )
        return original(*args, **kwargs)

    with patch.object(search, "search_public_rust", configured):
        worlds, _, elapsed = study.capture_candidates(battle, team, model, memory, history)
    used = [world for world in worlds if world.used]
    expected = live["opponent_replies"]
    if len(used) != len(expected):
        raise ValueError(f"World count differs: {len(used)} vs {len(expected)}")
    if [len(w["selected_wires"]) for w in expected] != live["opponent_columns"]:
        raise ValueError("Live column audit is inconsistent")

    output = []
    for index, (world, record) in enumerate(zip(used, expected, strict=True)):
        root, side = world.root, world.root.opp_side_idx
        state = root.battle
        kind = state.request_kind(side)
        moves, species = search._extract_rust_request_meta(state.request(side))
        legal = ["<wait>"] if kind == "wait" else list(map(str, state.legal_choices(side)))
        selected = ["<wait>"] if kind == "wait" else list(world.selected)
        if kind != record["kind"] or not np.isclose(
            world.weight, record["weight"], atol=1e-12, rtol=0
        ):
            raise ValueError(f"World {index} kind or weight differs")
        if selected != record["selected_wires"] or list(world.own) != note["actions"]:
            raise ValueError(f"World {index} ordered live opponent or own candidates differ")
        if len(selected) > width or len(set(selected)) != len(selected):
            raise ValueError("Invalid selected width or duplicate columns")
        if not set(selected) <= set(legal) or not set(world.fetched) <= set(legal):
            raise ValueError("Opponent candidate violates reconstructed legal mask")
        own_legal = set(map(str, state.legal_choices(root.our_side_idx)))
        if not set(world.own) <= own_legal:
            raise ValueError("Own candidate violates reconstructed legal mask")
        if world.fetched:
            baseline = search.opponent_shortlist(list(world.fetched.items()), 8)
        else:
            baseline = legal[:8]
        if baseline != record["baseline_wires"]:
            raise ValueError(f"World {index} baseline candidates differ")
        signatures = {wire: audit.wire_signature(wire, moves, species) for wire in legal}
        for field, wires in (("selected", selected), ("baseline", baseline)):
            if json.dumps([signatures[w] for w in wires]) != json.dumps(record[field]):
                raise ValueError(f"World {index} {field} semantic signatures differ")
        output.append(
            dict(
                weight=world.weight,
                kind=kind,
                legal_count=len(legal),
                fetched_count=len(world.fetched),
                legal_identities=identity_pairs(signatures.values()),
                fetched_identities=identity_pairs(signatures[w] for w in world.fetched),
                selected_wires=selected,
                identities=[tuple(semantic(s) for s in signatures[w]) for w in selected],
                probabilities=priors(selected, world.fetched),
                baseline_identities=[tuple(semantic(s) for s in signatures[w]) for w in baseline],
                baseline_probabilities=priors(baseline, world.fetched),
                full_fetch_identities=[
                    tuple(semantic(s) for s in signatures[w]) for w in (world.fetched or selected)
                ],
                full_fetch_probabilities=priors(list(world.fetched) or selected, world.fetched),
            )
        )
    return output, elapsed


def replay_game(bundle, trace, model):
    if (
        bundle["open_team_sheets"] != "reject"
        or bundle["player_side"] not in {"p1", "p2"}
        or any(m[:2] in (["", "showteam"], ["", "split"]) for m in bundle["messages"])
    ):
        raise ValueError("Private-information boundary violation")
    decisions = bundle["decisions"]
    if len(decisions) != len(trace):
        raise ValueError("Trace length differs")
    latest = {d["turn"]: i for i, d in enumerate(decisions) if d["phase"] == "move"}
    pending, output = {}, []
    for i, d in enumerate(decisions):
        if d["phase"] != "move":
            continue
        row = dict(tag=bundle["battle_tag"], index=i, turn=d["turn"])
        note = trace[i].get("notes", {}).get("rust_decision", {})
        if latest[d["turn"]] != i:
            output.append(dict(row, status="excluded", reason="superseded_request"))
        elif audit.live_trace(trace, d)["status"] != "matched" or note.get("mode") != "rust-search":
            output.append(dict(row, status="excluded", reason="missing_live_search"))
        elif not note.get("reply_audit", {}).get("opponent_replies"):
            output.append(dict(row, status="excluded", reason="missing_live_replies"))
        else:
            pending[d["observation_cutoff"]] = (i, row)
    if not pending:
        return output

    # The player receives no outcome labels, future choices or future messages.
    payload = {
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
    payload["decisions"] = [
        {"chosen_order": d["chosen_order"]} if d["phase"] == "team_preview" else {}
        for d in decisions
    ]
    player, tag = _replay_player(payload)
    team = bundle["own_packed_team"]
    player.config = replace(player.config, capture_unknown_species=False)
    player._guarded = lambda battle, kind, decide, fallback: decide()
    history = ContextOrder()
    bind_own_team(team)

    def observe(_tag, message):
        if len(message) > 1:
            history.observe(["|" + "|".join(message[1:])])

    def decide(battle):
        rebuilt = player._decision_replay_recorder._stream(tag).decisions[-1]
        requested = pending.pop(rebuilt["observation_cutoff"], None)
        if requested is None:
            return player.choose_random_move(battle)
        i, row = requested
        if any(hasattr(battle, key) for key in ("_vgc_direct_root", "_vgc_direct_side")):
            raise ValueError("Replay exposes a private simulator root")
        changed = [key for key in BOUNDARY_FIELDS if rebuilt[key] != decisions[i][key]]
        try:
            if changed:
                raise ValueError(f"Prefix mismatch: {changed}")
            note = trace[i]["notes"]["rust_decision"]
            worlds, elapsed = capture(
                battle, team, model, player._memory_for(battle), history, note
            )
            output.append(dict(row, status="ok", worlds=worlds, rank_ms=elapsed))
        except ValueError as error:
            output.append(dict(row, status="excluded", reason=str(error)))
        return player.choose_random_move(battle)

    async def replay():
        room = [f">{tag}"]
        cutoff = max(pending)
        for message in bundle["messages"][:cutoff]:
            await player._handle_battle_message([room, list(map(str, message))])

    player._observe_raw_protocol_line = observe
    player.decide = decide
    asyncio.run(replay())
    if pending:
        raise ValueError("Some requested prefixes were not rebuilt")

    # Only after all predictions for this game are complete do we read human execution labels.
    records, markers, label_audit, parse_error = audit.protocol_evidence(bundle)
    for row in output:
        if row["status"] != "ok":
            continue
        d = decisions[row["index"]]
        observed = records.get(markers.get(d["observation_cutoff"]))
        if observed is None or observed["turn"] != d["turn"]:
            row.update(status="excluded", reason=parse_error or "no_public_label")
        else:
            row["components"] = audit.observed_components(observed, label_audit)
    return sorted(output, key=lambda x: x["index"])


def plan():
    games = list(map(json.loads, TEST.read_text().splitlines()))
    training_tags = {
        json.loads(line)["battle_tag"]
        for name in TRAIN
        for line in (Path("runs") / name / "ladder.jsonl").read_text().splitlines()
    }
    if len(games) != 200 or len({g["battle_tag"] for g in games}) != 200:
        raise ValueError("Expected 200 distinct held-out games")
    if {g["battle_tag"] for g in games} & training_tags:
        raise ValueError("Training/test games overlap")
    if digest(CHECKPOINT) != LADDER_SHA256 or {g["checkpoint_sha256"] for g in games} != {
        LADDER_SHA256
    }:
        raise ValueError("Checkpoint drift")
    source_files = [
        Path(__file__),
        Path(study.__file__),
        Path(audit.__file__),
        Path(search.__file__),
        Path("src/vgc/rl/v5_live.py"),
        Path("src/vgc/rl/replica_search.py"),
        Path("data/usage/set_priors.json"),
        Path("data/usage/spreads.json"),
    ]
    return games, dict(
        checkpoint=LADDER_SHA256,
        ledger=digest(TEST),
        sources={str(p): digest(p) for p in source_files},
        games=[
            dict(
                tag=g["battle_tag"],
                arm=g["rust_search_settings"]["ablation"],
                bundle=digest(Path(g["state_replay_path"])),
                trace=digest(Path(g["trace_path"])),
            )
            for g in games
        ],
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--limit", type=int, default=200)
    args = parser.parse_args()
    torch.set_num_threads(1)
    games, config = plan()
    dest = OUT / "test"
    dest.mkdir(parents=True, exist_ok=True)
    plan_path = OUT / "plan.json"
    if plan_path.exists() and json.loads(plan_path.read_text()) != config:
        raise ValueError("Replay inputs changed")
    save_json(plan_path, config)
    model = load_live_rust_policy(CHECKPOINT, device="cpu", auto_expand_dex=False)
    for i, game in enumerate(games[: args.limit]):
        path = dest / f"{i:03}.json"
        if path.exists():
            if json.loads(path.read_text())["tag"] != game["battle_tag"]:
                raise ValueError("Saved replay game changed")
            continue
        bundle = json.loads(Path(game["state_replay_path"]).read_text())
        trace = json.loads(Path(game["trace_path"]).read_text())
        rows = replay_game(bundle, trace, model)
        save_json(
            path,
            dict(
                tag=game["battle_tag"],
                opponent=game["opponent"].lower(),
                arm=game["rust_search_settings"]["ablation"],
                rows=rows,
            ),
        )
        print(i + 1, len(rows), sum(r["status"] == "ok" for r in rows), flush=True)


if __name__ == "__main__":
    main()
