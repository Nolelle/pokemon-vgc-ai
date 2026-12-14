#!/usr/bin/env python
"""Seat-swapped head-to-head of two Rust policy checkpoints on unseen holdout teams.

Two modes:
- ``search``: both sides play the ladder's default ``rust-search`` stack (preview search +
  matrix turn search with ladder defaults: worlds=10, actions=8, seeds=4, iterations=2000,
  ``select_search_action_index``). Each pair = the same two teams and battle seed played
  twice with the checkpoints swapped between seats. Pairs run in parallel worker processes
  and are appended to a JSONL file, so an interrupted run resumes where it stopped.
- ``raw``: argmax neural policy vs argmax neural policy in the batched Rust VecEnv
  (``distill_rust_policy.eval_student_vs_teacher``), seat-swapped, many games.

Usage:
    .venv/bin/python offline/h2h_checkpoints.py search \
      --a runs/rust_v4g_m256_l6_regmd/policy_3000007.pt \
      --b runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt \
      --pairs 100 --workers 4 --out runs/h2h/v4g_vs_v4fsd2_search.jsonl
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import sys
import time
from pathlib import Path
from typing import Any

PROJECT = Path(__file__).resolve().parents[1]
HOLDOUT = PROJECT / "data/selfplay/md_holdout_manifest.json"


def _load_holdout() -> list[tuple[str, str]]:
    rows = json.loads(HOLDOUT.read_text())
    return [(r["file"], (HOLDOUT.parent / r["file"]).read_text().strip()) for r in rows]


def _schedule(pairs: int, seed: int) -> list[dict[str, Any]]:
    rng = random.Random(seed)
    teams = _load_holdout()
    out = []
    for i in range(pairs):
        (f1, _), (f2, _) = rng.sample(teams, 2)
        out.append(
            {
                "pair": i,
                "t1": f1,
                "t2": f2,
                "battle_seed": [rng.randint(1, 60000) for _ in range(4)],
                "rng_seed": seed * 1000 + i * 2,
            }
        )
    return out


def _play_game(worker, game_id, teams, policies, space, battle_seed, rng_seed, cfg) -> dict[str, Any]:
    import numpy as np

    from vgc.battle_memory import BattleMemory
    from vgc.models import PolicyConfig
    from vgc.rl.env import DirectBattle
    from vgc.rl.rust_search import (
        RustExactMirror,
        search_public_rust,
        search_teampreview_rust,
        select_search_action_index,
    )

    rng = {"p1": np.random.default_rng(rng_seed), "p2": np.random.default_rng(rng_seed + 10007)}
    db = DirectBattle.start(worker, game_id, teams["p1"], teams["p2"], seed=battle_seed)
    mem = {s: BattleMemory(game_id) for s in ("p1", "p2")}
    for s in ("p1", "p2"):
        mem[s].our_role = s
    mirrors = {
        s: RustExactMirror(teams[s], PolicyConfig(exact_search_total_hypotheses=cfg["worlds"]))
        for s in ("p1", "p2")
    }

    def _sync() -> None:
        for s in ("p1", "p2"):
            lines = db.last_lines.get(s) or []
            mem[s].observe_protocol([line.split("|") for line in lines if line])
            setattr(db.battles[s], "_vgc_battle_memory", mem[s])

    _sync()
    rust_b = worker._games[game_id].battle
    pv_mask = np.ones(space.preview_size, dtype=bool)
    pv_cmds = {}
    preview_s = {}
    for s_idx, s in enumerate(("p1", "p2")):
        started = time.monotonic()
        obs = rust_b.encode_rich(s_idx)
        cmd, _ = search_teampreview_rust(
            db.battles[s], teams[s], policies[s], obs, pv_mask,
            seed=int(rng[s].integers(0, 2**31)),
        )
        pv_cmds[s] = cmd.lstrip("/")
        preview_s[s] = time.monotonic() - started
    db.step(pv_cmds)
    _sync()

    lat: list[float] = []
    by_side = {"p1": [], "p2": []}
    for _ in range(60):
        if rust_b.over or db.ended:
            break
        choices = {}
        for s_idx, s in enumerate(("p1", "p2")):
            if rust_b.request_kind(s_idx) == "wait":
                continue
            t0 = time.monotonic()
            res, _ = search_public_rust(
                db.battles[s], teams[s], policies[s],
                worlds=cfg["worlds"], actions=cfg["actions"], seeds=cfg["seeds"],
                iterations=cfg["iterations"], seed=int(rng[s].integers(0, 2**31)),
                mirror=mirrors[s], memory=mem[s], second_turn_branch=1,
            )
            lat.append(time.monotonic() - t0)
            by_side[s].append(lat[-1])
            wire = res.actions[select_search_action_index(res, rng[s])]
            legal = {str(c) for c in rust_b.legal_choices(s_idx)}
            if wire not in legal:
                if cfg.get("strict"):
                    raise ValueError(f"Illegal search action for {s}: {wire}")
                wire = next((a for a in res.actions if a in legal), next(iter(legal)))
            choices[s] = wire
        if not choices:
            break
        db.step(choices)
        _sync()
    winner, turns = rust_b.winner, int(rust_b.turn)
    finished = rust_b.over or db.ended
    db.close()
    if cfg.get("strict") and not finished:
        raise ValueError("Unfinished game")
    return {"winner": winner, "turns": turns, "lat": lat, "by_side": by_side,
            "preview_s": preview_s}


def _worker(args: tuple) -> None:
    jobs, a_path, b_path, device, cfg, out_path, lock = args
    import pikapro

    from vgc.rl.replica_engine import ReplicaRustWorker
    from vgc.rl.rust_policy import load_rust_policy

    team_text = dict(_load_holdout())
    pol = {"A": load_rust_policy(a_path, device), "B": load_rust_policy(b_path, device)}
    space = pikapro.ActionSpace("championsvgc")
    with ReplicaRustWorker() as worker:
        for job in jobs:
            teams = {"p1": team_text[job["t1"]], "p2": team_text[job["t2"]]}
            for leg, seats in (("a_p1", {"p1": "A", "p2": "B"}), ("a_p2", {"p1": "B", "p2": "A"})):
                t0 = time.monotonic()
                try:
                    g = _play_game(
                        worker, f"h2h-{job['pair']}-{leg}", teams,
                        {s: pol[seats[s]] for s in seats}, space,
                        job["battle_seed"], job["rng_seed"] + (leg == "a_p2"), cfg,
                    )
                    a_side = 0 if seats["p1"] == "A" else 1
                    score = 0.5 if g["winner"] is None else float(g["winner"] == a_side)
                    rec = {**job, "leg": leg, "a_score": score, "turns": g["turns"],
                           "lat_p50": sorted(g["lat"])[len(g["lat"]) // 2] if g["lat"] else None,
                           "secs": round(time.monotonic() - t0, 1)}
                except Exception as exc:  # record and continue; errors are reported, not scored
                    rec = {**job, "leg": leg, "a_score": None, "error": repr(exc)}
                with lock:
                    with open(out_path, "a") as fh:
                        fh.write(json.dumps(rec) + "\n")


def summarize(path: Path) -> dict[str, Any]:
    rows = [json.loads(line) for line in path.read_text().splitlines() if line.strip()]
    latest = {(r["pair"], r["leg"]): r for r in rows if r.get("a_score") is not None}
    scored = list(latest.values())
    errors = sum(1 for r in rows if r.get("a_score") is None)
    by_pair: dict[int, list[float]] = {}
    for r in scored:
        by_pair.setdefault(r["pair"], []).append(r["a_score"])
    full = [v for v in by_pair.values() if len(v) == 2]
    n = len(scored)
    wr = sum(r["a_score"] for r in scored) / max(n, 1)
    # CI from complete pairs as the independent unit (seat-swap legs are correlated).
    pm = [sum(v) / 2 for v in full]
    if len(pm) > 1:
        mean = sum(pm) / len(pm)
        sd = math.sqrt(sum((x - mean) ** 2 for x in pm) / (len(pm) - 1))
        half = 1.96 * sd / math.sqrt(len(pm))
        ci = [round(mean - half, 4), round(mean + half, 4)]
    else:
        mean, ci = wr, [0.0, 1.0]
    split = {"both_A": sum(1 for v in full if sum(v) == 2), "split": sum(1 for v in full if sum(v) == 1),
             "both_B": sum(1 for v in full if sum(v) == 0)}
    return {"games": n, "errors": errors, "complete_pairs": len(full), "a_win_rate": round(wr, 4),
            "pair_mean": round(mean, 4), "ci95": ci, "pair_outcomes": split}


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mode", choices=("search", "raw", "summary"))
    p.add_argument("--a", type=Path, required=False)
    p.add_argument("--b", type=Path, required=False)
    p.add_argument("--pairs", type=int, default=100)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--device", default="mps")
    p.add_argument("--seed", type=int, default=20261211)
    p.add_argument("--worlds", type=int, default=10)
    p.add_argument("--actions", type=int, default=8)
    p.add_argument("--seeds", type=int, default=4)
    p.add_argument("--iterations", type=int, default=2000)
    p.add_argument("--threads", type=int, default=4)
    p.add_argument("--out", type=Path)
    args = p.parse_args()

    if args.mode == "summary":
        print(json.dumps(summarize(args.out), indent=2))
        return 0

    if args.mode == "raw":
        import numpy as np
        import pikapro.rl as rl

        sys.path.insert(0, str(PROJECT / "selfplay"))
        from distill_rust_policy import eval_student_vs_teacher

        from vgc.rl.rust_policy import load_rust_policy

        teams = [t for _, t in _load_holdout()]
        pool = rl.TeamPool(teams, "championsvgc")
        a = load_rust_policy(args.a, args.device)
        b = load_rust_policy(args.b, args.device)
        results = []
        for k in range(10):  # 10 independent seeds -> spread gives an honest CI
            results.append(eval_student_vs_teacher(a, b, pool, pairs=args.pairs // 10,
                                                   threads=args.threads, seed=args.seed + k))
        arr = np.asarray(results)
        half = 1.96 * arr.std(ddof=1) / math.sqrt(len(arr))
        out = {"games": 2 * (args.pairs // 10) * 10, "a_win_rate": round(float(arr.mean()), 4),
               "ci95": [round(float(arr.mean() - half), 4), round(float(arr.mean() + half), 4)],
               "per_seed": results}
        print(json.dumps(out, indent=2))
        if args.out:
            args.out.parent.mkdir(parents=True, exist_ok=True)
            args.out.write_text(json.dumps(out, indent=2))
        return 0

    args.out.parent.mkdir(parents=True, exist_ok=True)
    done: set[tuple[int, str]] = set()
    if args.out.exists():
        for line in args.out.read_text().splitlines():
            if line.strip():
                r = json.loads(line)
                if r.get("a_score") is not None:
                    done.add((r["pair"], r["leg"]))
        # drop errored rows' pairs from "done" so they are retried; keep the file append-only
    jobs = [j for j in _schedule(args.pairs, args.seed)
            if not {(j["pair"], "a_p1"), (j["pair"], "a_p2")} <= done]
    print(f"{len(jobs)} pairs to play ({args.pairs - len(jobs)} already done)", flush=True)
    cfg = {"worlds": args.worlds, "actions": args.actions, "seeds": args.seeds, "iterations": args.iterations}
    ctx = mp.get_context("spawn")
    lock = ctx.Manager().Lock()
    chunks = [jobs[i :: args.workers] for i in range(args.workers)]
    with ctx.Pool(args.workers) as pool:
        pool.map(_worker, [(c, args.a, args.b, args.device, cfg, args.out, lock) for c in chunks if c])
    print(json.dumps(summarize(args.out), indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
