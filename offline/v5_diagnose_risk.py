"""Paired width and opponent-response sensitivity on saved public Showdown requests."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
import numpy as np
import pikapro
import torch

from offline import v5_coverage_depth_replay as replay, v5_full_game as base
from offline.v5_coverage_depth import choose
from offline import audit_ladder_decisions as audit
from vgc.rl import rust_search as search
from vgc.rl.replica_search import search_sampled_worlds

OUT = Path("runs/v5_diagnose_risk")
LOG = Path("runs/ladder-v5-coverage/ladder.jsonl")
RISK = (0, 0.25, 0.5, 0.75, 1)
SEED = 11262026


def resolve(final, rows, live, limit, risk):
    # Use the same world, row and column payoffs; only alter the solver objective and column cap.
    public = object()
    subsets = []
    samples = []
    for i, (r, w) in enumerate(zip(rows, live, strict=True)):
        wires = w["baseline_wires" if limit == 8 else "selected_wires"]
        ix = [r["columns"].index(x) for x in wires]
        subsets.append((tuple(wires), r["matrix"][:, ix], np.asarray(r["prior"])[ix]))
        samples.append(search.SampledWorld(i, i, r["weight"]))
    return search_sampled_worlds(
        public,
        samples,
        lambda obs: final.actions if obs is public else subsets[obs][0],
        lambda idx, own, opp: subsets[idx][1],
        action_key=str,
        max_actions=8,
        max_opponent_actions=limit,
        max_worlds=10,
        iterations=2000,
        worst_case_weight=risk,
        opponent_priors=lambda obs, orders: subsets[obs][2],
    )


def inspect(battle, team, model, memory, history, note, row):
    mirror = replay.CaptureMirror(team, history)
    snapshots = []
    try:
        with patch.object(
            search, "search_sampled_worlds", replay.solver_capture(snapshots, search_sampled_worlds)
        ):
            final, meta = search.search_public_rust(
                battle,
                team,
                model,
                worlds=10,
                actions=8,
                seeds=4,
                iterations=2000,
                seed=note["search_seed"],
                mirror=mirror,
                memory=memory,
                opponent_actions=24,
                record_replies=True,
            )
        ((_, rows),) = snapshots
        live = meta["opponent_replies"]
        if len(live) != len(rows) or list(final.actions) != note["actions"]:
            raise ValueError("Root action drift")
        decisions = {}
        diagnostics = {}
        width = note["reply_audit"]["opponent_width_effective"]
        actual = note["reply_audit"]["opponent_replies"]
        columns_match = all(
            w["selected_wires"] == candidate["selected_wires" if width == 24 else "baseline_wires"]
            for w, candidate in zip(actual, live, strict=True)
        )
        for n in (8, 24):
            for risk in RISK:
                result = resolve(final, rows, live, n, risk)
                if n == 24 and risk == 0.5:
                    np.testing.assert_allclose(
                        result.probabilities, final.probabilities, atol=1e-6, rtol=0
                    )
                key = f"{n}/{risk}"
                action, idx = choose(result.actions, result.probabilities, note["selection_state"])
                decisions[key] = action
                ev = security = tail = prior_tail = 0.0
                for r, w, cols, q in zip(
                    rows, live, result.opponent_actions, result.opponent_probabilities, strict=True
                ):
                    ix = [r["columns"].index(x) for x in cols]
                    pay = r["matrix"][idx, ix]
                    p = np.array(r["prior"])[ix]
                    p /= p.sum()
                    extra = np.array([c not in w["baseline_wires"] for c in cols])
                    ev += r["weight"] * float(pay @ p)
                    security += r["weight"] * float(min(pay))
                    tail += r["weight"] * float(np.array(q)[extra].sum())
                    prior_tail += r["weight"] * float(p[extra].sum())
                total = sum(r["weight"] for r in rows)
                diagnostics[key] = [x / total for x in (ev, security, tail, prior_tail)]
        # No actual opponent order is used in any of the ten policy choices.
        actions = list(dict.fromkeys(decisions.values()))
        observed = []
        if all(x["kind"] != "unknown" for x in row["components"]):
            worlds = [
                audit.SearchedWorld(
                    r["root"], r["weight"], tuple(r["columns"]), tuple(r["strategy"])
                )
                for r in rows
            ]
            _, contexts = audit.coverage(
                [(w.root, w.weight) for w in worlds], worlds, row["components"]
            )
            rng = np.random.default_rng(note["search_seed"] + SEED)
            seeds = [tuple(map(int, rng.integers(0, 2**16, 4))) for _ in range(8)]
            for _, w, wires, omitted in contexts:
                root = w.root
                if len(wires) > 8 or not set(actions) <= {
                    str(a) for a in root.battle.legal_choices(root.our_side_idx)
                }:
                    continue
                if len(actions) > 1:
                    vals = audit.rollout_values(
                        root, actions, wires, model, pikapro.ActionSpace("championsvgc"), seeds, 2
                    )
                    values = vals.mean(axis=1).tolist()
                else:
                    values = None
                observed.append(
                    dict(
                        weight=float(w.weight), variants=len(wires), values=values, omitted=omitted
                    )
                )
        return dict(
            width=width,
            columns_match=columns_match,
            live_match=decisions[f"{width}/0.5"] == note["chosen_wire"],
            decisions=decisions,
            actions=actions,
            metrics=diagnostics,
            observed=observed,
        )
    finally:
        mirror.close()


def run(i, game, model):
    state = json.loads(Path(game["state_replay_path"]).read_text())
    traces = json.loads(Path(game["trace_path"]).read_text())
    available = [j for j, d in enumerate(state["decisions"]) if d["phase"] == "move"]
    if not available:
        return []
    selected = [available[0]]
    if len(available) > 1:
        selected.append(int(np.random.default_rng(SEED + i).choice(available[1:])))
    records, markers, labels, _ = audit.protocol_evidence(state)
    requests = []
    for j in selected:
        d = state["decisions"][j]
        if audit.live_trace(traces, d)["status"] != "matched":
            raise ValueError("Trace mismatch")
        rec = records.get(markers.get(d["observation_cutoff"]))
        comps = (
            audit.observed_components(rec, labels)
            if rec and rec["turn"] == d["turn"]
            else [{"kind": "unknown"}] * 2
        )
        requests.append(
            dict(decision_sequence=j, turn=d["turn"], components=comps, changed=True, game=i)
        )
    with patch.object(replay, "full_search", inspect):
        result = replay.replay_game(state, traces, model, requests)
    if len(result) != len(requests) or any(
        r["status"] != "ok" or not r["belief_hash_match"] for r in result
    ):
        raise ValueError([r.get("reason") for r in result])
    return result


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--worker", type=int, choices=(0, 1), required=True)
    args = p.parse_args()
    torch.set_num_threads(1)
    base.readiness()
    model = base.load_parent(base.CHECKPOINT)
    inputs = [__file__, replay.__file__, search.__file__, audit.__file__, LOG, base.CHECKPOINT]
    identity = {str(x): base.digest(x) for x in inputs}
    games = [json.loads(line) for line in LOG.read_text().splitlines()]
    assert len(games) == 200 and base.digest(base.CHECKPOINT) == base.LADDER_SHA256
    OUT.mkdir(exist_ok=True)
    for i in range(args.worker, len(games), 2):
        path = OUT / f"game{i:03}.json"
        if path.exists():
            if json.loads(path.read_text())["identity"] != identity:
                raise ValueError("Source drift")
            continue
        rows = run(i, games[i], model)
        base.save_json(path, dict(identity=identity, tag=games[i]["battle_tag"], rows=rows))
        print(i, len(rows), sum(r["live_match"] for r in rows), flush=True)


if __name__ == "__main__":
    main()
