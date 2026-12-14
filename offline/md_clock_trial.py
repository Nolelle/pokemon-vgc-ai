"""Serial move-search trial using real closed-sheet prefixes and recorded budgets.

Runs the existing deadline worker, including fallback generation, search and order
resolution. Compare the returned preferred orders to the matching unbounded audit.
Does not send orders or run team preview.
"""

from __future__ import annotations

import argparse
import json
import threading
import time
from collections import Counter
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from offline import audit_ladder_decisions as audit
from offline.arena_md_ability import fill_abilities
from offline.evaluate_md_waves import CHAMP, digest
from vgc.clock import Budget, run_with_deadline

ROOT = Path("runs/roadmap_dec12")


def run_decision(player, channel, battle, decision, rebuilt, evidence, trace, policy, space, args):
    if any(
        decision[k] != rebuilt[k]
        for k in ("state_sha256", "legal_actions_sha256", "observation_cutoff")
    ):
        raise ValueError("Unmatched public state")
    if not channel.needs_action or hasattr(battle, "_vgc_direct_root"):
        raise ValueError("Unverified observation")
    prior = trace[decision["observation_cutoff"]]
    clock = prior["live_trace"]["clock"]
    if clock["battle_tag"] != battle.battle_tag or clock["turn"] != battle.turn:
        raise ValueError("Wrong request budget")
    budget = Budget(
        seconds=clock["budget_s"], kind=clock["decision_kind"], bank_left_s=clock["bank_left_s"]
    )
    if not budget.seconds or budget.seconds <= 0:
        raise ValueError("Missing deadline")
    legal = audit.enumerate_joint_orders(battle)
    cancel = threading.Event()
    start = time.monotonic()

    def decide():
        audit.bind_own_team(player._own_packed_team)
        mirror = audit.AuditMirror(player._own_packed_team, 10)
        try:
            result, info = audit.search.search_public_rust(
                battle,
                player._own_packed_team,
                policy,
                worlds=10,
                actions=8,
                seeds=4,
                iterations=2000,
                seed=1000,
                memory=player._memory_for(battle),
                mirror=mirror,
            )
            preferred = result.actions[int(np.argmax(result.probabilities))]
            order = audit.search.match_pikapro_choice_to_order(preferred, battle, legal)
            if order is None or info.get("fallback"):
                raise ValueError("Unresolved search order")
            return audit.choice_wire_message(order), bool(info.get("budget_trimmed"))
        finally:
            mirror.close()

    def fallback():
        order = player._run_isolated(lambda: player._cheap_order(battle), None)[0]
        wire = audit.choice_wire_message(order)
        if not any(audit.choice_wire_message(o) == wire for o in legal):
            raise ValueError("Illegal fallback")
        return wire

    result = run_with_deadline(
        lambda: player._run_isolated(decide, cancel, start + budget.seconds)[0],
        fallback,
        budget,
        slot=player._worker_slot(battle),
        owner=battle.battle_tag,
        cancel=cancel,
    )
    elapsed = time.monotonic() - start
    if result.reason != "none":
        cancel.set()
        raise RuntimeError(f"Deadline worker: {result.reason} {result.error}")
    wire, trimmed = result.value
    return dict(
        status="ok",
        elapsed=elapsed,
        budget=budget.seconds,
        trimmed=trimmed,
        preferred=wire,
        changed=wire != prior["search"]["top_wire"],
    )


def trial(path, model, variant, limit):
    with path.open() as f:
        header = json.loads(next(f))
        records = {(r["battle_tag"], r["decision_sequence"]): r for r in map(json.loads, f)}
    if header["checkpoint_sha256"] != digest(CHAMP) or len(records) != 591:
        raise ValueError("Wrong checkpoint or incomplete audit")
    settings = header["settings"]
    if [
        settings[k] for k in ("worlds", "actions", "seeds", "seed", "iterations", "rollout_turns")
    ] != [10, 8, 4, 1000, 2000, 1]:
        raise ValueError("Unmatched audit settings")
    args = SimpleNamespace(
        ladder_log=Path("runs/ladder.jsonl"), sessions=audit.SESSIONS, game=None, outcome="all"
    )
    rows = []
    with (
        patch.object(audit, "analyze_decision", run_decision),
        patch.object(audit.search, "_opponent_sets", fill_abilities)
        if variant == "ability"
        else nullcontext(),
    ):
        for game, index in audit.select_games(args):
            bundle = audit.read_json(game["state_replay_path"])
            pending = {}
            trace = {}
            for n, d in enumerate(bundle["decisions"]):
                if d["phase"] != "move":
                    continue
                key = (bundle["battle_tag"], n)
                ref = records.pop(key)
                if ref["status"] != "ok":
                    raise ValueError("Failed reference decision")
                trace[d["observation_cutoff"]] = ref
                pending[n] = dict(tag=key[0], turn=d["turn"], seq=n)
                if limit and len(pending) + len(rows) >= limit:
                    break

            def emit(row):
                if row["status"] != "ok":
                    raise ValueError(row)
                rows.append(row)

            audit.audit_game(bundle, trace, pending, model, args, emit)
            print(index, len(rows), flush=True)
            if limit and len(rows) >= limit:
                break
    if len(rows) != (limit or 591) or (not limit and records):
        raise ValueError("Incomplete serial trial")
    times = np.array([r["elapsed"] for r in rows])
    return dict(
        variant=variant,
        audit=digest(path),
        runner=digest(Path(__file__)),
        rows=rows,
        summary=dict(
            decisions=len(rows),
            median=np.median(times),
            p95=np.percentile(times, 95),
            maximum=times.max(),
            overruns=sum(r["elapsed"] > r["budget"] for r in rows),
            trimmed=sum(r["trimmed"] for r in rows),
            changed=sum(r["changed"] for r in rows),
            budgets=dict(Counter(r["budget"] for r in rows)),
        ),
    )


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--variant", choices=("ability", "champion"), required=True)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    base = audit.load_rust_policy(CHAMP)
    path = (
        ROOT / "abilities.jsonl" if args.variant == "ability" else Path("runs/md_decisions.jsonl")
    )
    results = trial(path, base, args.variant, args.limit)
    with args.out.open("x") as f:
        json.dump(results, f, indent=2)
    print(results["summary"])


if __name__ == "__main__":
    main()
