"""Paired terminal continuations of mapped search overrides under a common observed reply."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np
import torch

from offline import audit_ladder_decisions as audit
from offline import v5_diagnose_regret as census
from offline.v5_public_mc import public_request, sample_choices
from offline.v52_continue import _check_fork
from vgc.actions import choice_wire_message
from vgc.models import PolicyConfig
from vgc.rl import rust_search as search
from vgc.rl.v5_live import V5RustExactMirror, load_live_rust_policy

OUT = census.OUT
SAMPLE_SEED = 49260206
PER_PHASE = 12
REPEATS = 16
MAX_REQUESTS = 1000
PHASES = ("early", "mid", "late")


def census_rows():
    rows = [r for shard in (0, 1) for r in map(json.loads, (OUT / f"census_{shard}.jsonl").read_text().splitlines())]
    keys = {(r["battle_tag"], r["decision_sequence"]) for r in rows}
    if len(rows) != len(keys) or len(rows) != 1768 or any(r["status"] != "ok" for r in rows):
        raise ValueError("census incomplete or failed")
    return rows


def sample():
    rows = census_rows()
    rng = np.random.default_rng(SAMPLE_SEED)
    selected = []
    for arm in census.ARMS:
        used = set()
        for phase in PHASES:
            eligible = [r for r in rows if r["arm"] == arm and r["phase_bin"] == phase
                        and r["mapped_override"] and r["joint_known"] and r["battle_tag"] not in used]
            count = 0
            for i in rng.permutation(len(eligible)):
                row = eligible[i]
                if row["battle_tag"] in used:
                    continue
                selected.append(row)
                used.add(row["battle_tag"])
                count += 1
                if count == PER_PHASE:
                    break
            if count != PER_PHASE:
                raise ValueError("insufficient distinct battles for stratified sample")
    return sorted(selected, key=lambda r: (r["battle_tag"], r["decision_sequence"]))


def compatible_roots(battle, team, memory, history, raw, row):
    mirror = V5RustExactMirror(team, PolicyConfig(exact_search_total_hypotheses=10),
                               history_provider=lambda _tag: history)
    compatible = []
    counts = Counter()
    for h in mirror.hypotheses(battle, memory=memory, worlds=10):
        root = mirror.build(battle, h, memory=memory)
        counts["worlds"] += 1
        if root.battle.request_kind(root.our_side_idx) != "move" or root.battle.request_kind(root.opp_side_idx) != "move":
            counts["request_kind"] += 1
            continue
        our_moves, our_species = search._extract_rust_request_meta(root.battle.request(root.our_side_idx))
        by_showdown_wire = {}
        for option in root.battle.legal_choices(root.our_side_idx):
            wire = str(option)
            mapped = search.match_pikapro_choice_to_order(wire, battle, raw["legal"], slot_moves=our_moves,
                                                        team_species=our_species)
            if mapped is not None:
                by_showdown_wire.setdefault(choice_wire_message(mapped), []).append(wire)
        labels = (row["raw_mapped"], row["played_mapped"])
        if not all(label in by_showdown_wire for label in labels):
            counts["own_mapping_missing"] += 1
            continue
        choices = []
        for label, preferred in zip(labels, (row["raw_wire"], row["played_wire"]), strict=True):
            wires = by_showdown_wire[label]
            choices.append(preferred if preferred in wires else sorted(wires)[0])
        if choices[0] == choices[1]:
            raise ValueError("distinct legal mapped actions collapsed to same simulator choice")
        moves, species = search._extract_rust_request_meta(root.battle.request(root.opp_side_idx))
        replies = []
        for option in root.battle.legal_choices(root.opp_side_idx):
            wire = str(option)
            signature = audit.wire_signature(wire, moves, species)
            if all(audit.matches(c, sig) for c, sig in zip(row["components"], signature, strict=True)):
                replies.append(wire)
        if not replies:
            counts["observed_reply_absent"] += 1
            continue
        counts["compatible"] += 1
        if len(replies) > 1:
            counts["target_ambiguous"] += 1
        compatible.append({"root": root, "weight": float(h.weight), "choices": choices,
                           "replies": replies, "world": counts["worlds"]-1})
    return mirror, compatible, dict(counts)


@torch.no_grad()
def terminal(model, compatible, seed):
    rng = np.random.default_rng(seed)
    weights = np.array([w["weight"] for w in compatible])
    groups = rng.choice(len(compatible), size=REPEATS, p=weights/weights.sum())
    sim = rng.integers(1, 65536, (REPEATS, 4))
    action = rng.integers(0, 2**63, REPEATS)
    streams = [np.random.default_rng(int(s)).random((2, MAX_REQUESTS + 1, 2)) for s in action]
    branches, roots, pairs, reply_choices = [], [], [], []
    for k, g in enumerate(groups):
        w = compatible[g]
        reply = rng.choice(w["replies"]).item()
        reply_choices.append(reply)
        root = w["root"]
        for wire in w["choices"]:
            clone = root.battle.fork(seed=sim[k].tolist())
            _check_fork(root.battle, clone)
            for seat, choice in sorted(((root.our_side_idx, wire), (root.opp_side_idx, reply))):
                if choice not in set(map(str, clone.legal_choices(seat))):
                    raise ValueError("illegal initial paired choice")
                clone.submit(seat, choice)
            branches.append(clone)
            roots.append(root)
            pairs.append(k)
    counts = np.zeros((len(branches), 2), dtype=int)
    space = branches[0].space
    for _ in range(MAX_REQUESTS):
        jobs = []
        for i, (clone, root, pair) in enumerate(zip(branches, roots, pairs, strict=True)):
            if clone.over:
                continue
            for seat in (0, 1):
                if clone.request_kind(seat) == "wait":
                    continue
                counts[i, seat] += 1
                jobs.append(public_request(i, root, clone, seat, streams[pair][seat, counts[i, seat]]))
        if not jobs:
            break
        for i, seat, wire in sample_choices(model, jobs, space):
            clone = branches[i]
            if wire not in set(map(str, clone.legal_choices(seat))):
                raise ValueError("illegal policy continuation")
            clone.submit(seat, wire)
    if not all(c.over for c in branches):
        raise ValueError("continuation failed to reach terminal")
    points = np.array([.5 if c.winner is None else float(c.winner == r.our_side_idx)
                       for c, r in zip(branches, roots, strict=True)]).reshape(REPEATS, 2)
    return {"points": points.tolist(), "world_indices": [compatible[i]["world"] for i in groups],
            "sim_seeds": sim.tolist(), "action_seeds": action.tolist(), "reply_wires": reply_choices,
            "requests": int(counts.sum()), "branches": len(branches)}


def analyze_game(game, model, row):
    bundle = audit.read_json(Path(game["state_replay_path"]))
    traces = audit.read_json(Path(game["trace_path"]))
    i = row["decision_sequence"]

    def analyze(battle, memory, history, raw, index, decision):
        if index != i or raw["raw_mapped"] != row["raw_mapped"] or decision["chosen_order_wire"] != row["played_mapped"]:
            raise ValueError("sample action drift")
        mirror, compatible, world_counts = compatible_roots(
            battle, bundle["own_packed_team"], memory, history, raw, row
        )
        try:
            metadata = [{k: v for k, v in w.items() if k != "root"} for w in compatible]
            result = {"sample": row, "world_counts": world_counts, "compatible": metadata,
                      "compatible_mass": sum(w["weight"] for w in compatible)}
            if not compatible:
                return dict(result, terminal_status="excluded", exclusion="no_compatible_world")
            note = traces[i]["notes"]["rust_decision"]
            observed_hits = []
            for world in note["reply_audit"]["opponent_replies"]:
                selected = any(all(audit.matches(c, sig) for c, sig in zip(row["components"], signatures, strict=True))
                               for signatures in world["selected"])
                observed_hits.append((world["weight"], selected))
            result["actual_observed_reply_in_columns"] = any(hit for _, hit in observed_hits)
            result["actual_observed_reply_column_mass"] = sum(w for w, hit in observed_hits if hit)/sum(w for w, _ in observed_hits)
            return dict(result, terminal_status="ok", **terminal(model, compatible, row["search_seed"] + SAMPLE_SEED))
        finally:
            mirror.close()

    return census.replay(bundle, traces, model, [i], analyze)[0]


def run(shard):
    torch.set_num_threads(1)
    rows = sample()[shard::2]
    game_by_tag = {g["battle_tag"]: g for g in census.games()}
    checkpoint = Path(game_by_tag[rows[0]["battle_tag"]]["checkpoint_path"])
    model = load_live_rust_policy(checkpoint, device="cpu")
    if audit.checkpoint_sha256(checkpoint) != game_by_tag[rows[0]["battle_tag"]]["checkpoint_sha256"]:
        raise ValueError("checkpoint mismatch")
    output = OUT / f"terminal_{shard}.jsonl"
    done = {r["battle_tag"] for r in map(json.loads, output.read_text().splitlines())} if output.exists() else set()
    with output.open("a") as stream:
        for i, row in enumerate(rows, start=1):
            if row["battle_tag"] in done:
                continue
            result = analyze_game(game_by_tag[row["battle_tag"]], model, row)
            stream.write(json.dumps(dict(result, arm=row["arm"], phase_bin=row["phase_bin"]), allow_nan=False) + "\n")
            stream.flush()
            print(shard, i, len(rows), row["arm"], row["phase_bin"], result["status"],
                  result.get("terminal_status"), result.get("reason"), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--shard", type=int, choices=(0, 1), required=True)
    run(p.parse_args().shard)
