"""Confirm the frozen selective 50:50 blend on independent saved positions."""

from __future__ import annotations

import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch

from offline import v5_selective as selective
from offline.v52_audit import interval
from offline.v52_continue import _check_fork
from offline.v5_scale import Budget, replay
from selfplay.v5_teacher import digest, json_digest, save_json
from vgc.rl.rust_search import select_search_action_index

mid = selective.mid
OUT = Path("runs/v5_selective/confirm")
SOURCE = Path("runs/v5_scale/repeat1")
SCREEN = Path("runs/v5_selective/screen")
ARMS = ("reference", "blend3")


def source_roots(pool):
    screen = [
        r for p in sorted(SCREEN.glob("*/roots.json")) for r in json.loads(p.read_text())["rows"]
    ]
    if len(screen) != 96:
        raise ValueError("Expected completed 96-position selection screen")
    screen_seeds = {r["game_seed"] for r in screen}
    screen_hashes = {r["obs_sha256"] for r in screen}
    sources = {str(p): digest(p) for p in sorted(SCREEN.glob("*/roots.json"))}
    sources[str(SCREEN / "summary.json")] = digest(SCREEN / "summary.json")
    rows = []
    for shard in range(4):
        p = SOURCE / str(shard) / "roots.json"
        data = json.loads(p.read_text())
        plan = data["plan"]
        if (
            plan["seed"] != 53260000
            or plan["shard"] != shard
            or plan["model"] != mid.LADDER_SHA256
            or plan["pool"] != json_digest(pool)
            or plan["team"] != digest(mid.TEAM)
        ):
            raise ValueError("Repeat1 source mismatch")
        sources[str(p)] = digest(p)
        for row in data["rows"]:
            if row["game_seed"] in screen_seeds or row["obs_sha256"] in screen_hashes:
                raise ValueError("Confirmation source overlaps selection screen")
            # Retain only replay inputs and the reference choice; no refined arm used.
            keys = (
                "side",
                "opponent",
                "target_turn",
                "realized_turn",
                "game_seed",
                "simulator_seed",
                "obs_sha256",
                "search_seed",
                "roster",
                "preview",
                "trace",
                "raw",
            )
            rows.append({**{k: row[k] for k in keys}, "reference": row["searches"]["10x4"]})
    if (
        len(rows) != 192
        or len({r["game_seed"] for r in rows}) != 192
        or len({r["obs_sha256"] for r in rows}) != 192
    ):
        raise ValueError("Expected 192 distinct fresh roots")
    if Counter(r["realized_turn"] for r in rows) != dict.fromkeys((2, 3, 4, 5), 48):
        raise ValueError("Confirmation turns are unbalanced")
    return rows, sources


def check_reference(base, want):
    if (
        base["choice"] != want["choice"]
        or base["actions"] != want["candidate_actions"]
        or base["worlds"] != want["worlds"]
    ):
        raise ValueError("Reference replay mismatch")
    np.testing.assert_array_equal(base["probabilities"], want["candidate_probs"])


def check_choice(row, arm):
    info = row["choices"][arm]
    mapped = info["mapped"]
    probs = list(mapped.values())
    rng = np.random.default_rng(row["search_seed"])
    rng.integers(0, 2**31)
    selected = list(mapped)[select_search_action_index(SimpleNamespace(probabilities=probs), rng)]
    if (
        not np.isclose(sum(probs), 1)
        or selected != info["choice"]
        or selected not in row["candidates"]
        or not 0 < info["elapsed_seconds"] < 1000
    ):
        raise ValueError("Frozen choice cannot be regenerated")


@torch.no_grad()
def run(shard, shards=2, resume=False):
    torch.set_num_threads(1)
    mid.readiness()
    if digest(mid.CHECKPOINT) != mid.LADDER_SHA256:
        raise ValueError("Checkpoint drift")
    _, pool = mid.load_pools()
    team = mid.TEAM.read_text().strip()
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    schedule, sources = source_roots(pool)
    schedule = schedule[shard::shards]
    out = OUT / str(shard)
    out.mkdir(parents=True, exist_ok=resume)
    plan = dict(
        shard=shard,
        shards=shards,
        repeats=24,
        terminal_seed=79260000 + shard,
        checkpoint=mid.LADDER_SHA256,
        team=digest(mid.TEAM),
        pool=json_digest(pool),
        arms=list(ARMS),
        budget=dict(worlds=10, seeds=4, actions=8, rollout_turns=1, iterations=2000),
        selection="frozen 50:50 selective two/three-turn blend",
        sources={**sources, **{str(p): digest(p) for p in [Path(__file__), *selective.SOURCES]}},
    )
    p = out / "plan.json"
    if resume and json.loads(p.read_text()) != plan:
        raise ValueError("Cannot resume after plan drift")
    save_json(p, plan)
    rows, cases = [], []
    with mid.ReplicaRustWorker() as worker:
        for i, old in enumerate(schedule):
            side = old["side"]
            game = replay(worker, old, pool, team)
            game.budget = Budget(10, 4)
            try:
                root = game.battle.fork()
                raw = mid.raw_first(game, side, model)
                if raw != old["raw"]:
                    raise ValueError("Raw policy drift")
                file = out / f"root{i:03}.json"
                if resume and file.exists():
                    saved = json.loads(file.read_text())
                    if (
                        saved["game_seed"] != old["game_seed"]
                        or saved["obs_sha256"] != old["obs_sha256"]
                    ):
                        raise ValueError("Saved root drift")
                    choices = saved["choices"]
                    detail = saved["detail"]
                else:
                    # Reuse the exact prior screen function. Other computed experimental arms
                    # are discarded without reading or comparing their terminal outcomes.
                    results, detail = selective.decisions(
                        game, side, model, old["search_seed"], raw
                    )
                    choices = {a: results[a] for a in ARMS}
                    detail = {
                        k: detail[k]
                        for k in (
                            "shortlist",
                            "rows",
                            "leaf_count",
                            "full_leaf_count",
                            "shallow",
                            "depth3",
                        )
                    }
                check_reference(choices["reference"], old["reference"])
                _check_fork(root, game.battle)
                if sha256(game.observation(side)[0].tobytes()).hexdigest() != old["obs_sha256"]:
                    raise ValueError("Search changed public view")
                candidates = list(dict.fromkeys(choices[a]["choice"] for a in ARMS))
                if not set(candidates) <= {str(c) for c in root.legal_choices(side)}:
                    raise ValueError("Illegal selected move")
                row = {
                    k: old[k]
                    for k in (
                        "side",
                        "opponent",
                        "target_turn",
                        "realized_turn",
                        "game_seed",
                        "simulator_seed",
                        "obs_sha256",
                        "search_seed",
                        "roster",
                    )
                }
                row.update(choices=choices, detail=detail, candidates=candidates)
                for arm in ARMS:
                    check_choice(row, arm)
                if resume and file.exists():
                    if row != saved:
                        raise ValueError("Saved decisions changed")
                else:
                    save_json(file, row)
                rows.append(row)
                cases.append((root, side, candidates))
                print(
                    f"{i + 1}/{len(schedule)}",
                    [
                        (
                            a,
                            round(c["elapsed_seconds"], 2),
                            c["choice"] == choices["reference"]["choice"],
                        )
                        for a, c in choices.items()
                    ],
                    flush=True,
                )
            finally:
                game.close()
    save_json(out / "roots.json", dict(plan=plan, rows=rows))
    points, replies, seeds, draws, branches = mid.continue_cases(
        model, cases, 24, plan["terminal_seed"], 32
    )
    for i, row in enumerate(rows):
        row.update(
            terminal=points[i].tolist(),
            replies=replies[i],
            seeds=seeds[i].tolist(),
            draws=draws[i].tolist(),
        )
    save_json(out / "results.json", dict(plan=plan, rows=rows, branches=branches))
    print("Complete", len(rows), branches, flush=True)


def verify():
    _, pool = mid.load_pools()
    expected, _ = source_roots(pool)
    source = {r["game_seed"]: r for r in expected}
    rows = []
    branches = 0
    for shard in range(2):
        out = OUT / str(shard)
        plan = json.loads((out / "plan.json").read_text())
        data = json.loads((out / "results.json").read_text())
        old = json.loads((out / "roots.json").read_text())
        if (
            plan != data["plan"]
            or plan != old["plan"]
            or plan["shard"] != shard
            or plan["arms"] != list(ARMS)
        ):
            raise ValueError("Confirmation plan drift")
        for path, want in plan["sources"].items():
            if digest(path) != want:
                raise ValueError(f"Source changed: {path}")
        if len(data["rows"]) != 96 or plan["repeats"] != 24:
            raise ValueError("Confirmation shard incomplete")
        rng = np.random.default_rng(plan["terminal_seed"])
        seeds = rng.integers(1, 65536, (len(data["rows"]), 24, 4)).tolist()
        draws = rng.integers(0, 2**63, (len(data["rows"]), 24)).tolist()
        count = 0
        for i, (r, before) in enumerate(zip(data["rows"], old["rows"], strict=True)):
            if any(r[k] != v for k, v in before.items()):
                raise ValueError("Pre-outcome decisions changed")
            src = source.pop(r["game_seed"])
            if src["obs_sha256"] != r["obs_sha256"] or src["roster"] != r["roster"]:
                raise ValueError("Mismatched game")
            if r["seeds"] != seeds[i] or r["draws"] != draws[i]:
                raise ValueError("Paired RNG drift")
            check_reference(r["choices"]["reference"], src["reference"])
            for arm in ARMS:
                check_choice(r, arm)
            vals = np.asarray(r["terminal"])
            if vals.shape != (24, len(r["candidates"])) or not np.isin(vals, [0, 0.5, 1]).all():
                raise ValueError("Invalid terminal matrix")
            if len(set(r["candidates"])) != len(r["candidates"]):
                raise ValueError("Duplicate branch")
            count += vals.size
            rows.append(r)
        if count != data["branches"]:
            raise ValueError("Branch count drift")
        branches += count
    if source or len(rows) != 192:
        raise ValueError("Missing confirmation rows")
    return rows, branches


def measure(rows):
    groups = [tuple(r["roster"]) for r in rows]
    reference = [r["choices"]["reference"]["choice"] for r in rows]
    challenger = [r["choices"]["blend3"]["choice"] for r in rows]
    outcomes = [
        dict(zip(r["candidates"], np.mean(r["terminal"], axis=0), strict=True)) for r in rows
    ]
    a = np.array([o[c] for o, c in zip(outcomes, reference, strict=True)])
    b = np.array([o[c] for o, c in zip(outcomes, challenger, strict=True)])
    time = {arm: np.array([r["choices"][arm]["elapsed_seconds"] for r in rows]) for arm in ARMS}
    result = dict(
        reference_score=float(a.mean()),
        blend_score=float(b.mean()),
        changed=sum(x != y for x, y in zip(reference, challenger, strict=True)),
        unconstrained=interval(b - a, groups),
        timing={},
        deadline={},
    )
    for arm, values in time.items():
        result["timing"][arm] = dict(
            mean=float(values.mean()),
            median=float(np.median(values)),
            p95=float(np.quantile(values, 0.95)),
            maximum=float(values.max()),
            over10=int((values > 10).sum()),
        )
    for limit in (10, 15):
        use = time["blend3"] <= limit
        result["deadline"][limit] = dict(
            score=float(np.where(use, b, a).mean()),
            paired=interval(np.where(use, b - a, 0), groups),
            completed=int(use.sum()),
            reference_completed=int((time["reference"] <= limit).sum()),
        )
    d = result["deadline"][10]["paired"]
    result["promotion_threshold_met"] = bool(d["gain"] >= 0.005 and d["ci95"][0] > 0)
    return result


def report():
    rows, branches = verify()
    result = dict(roots=len(rows), branches=branches, **measure(rows))
    save_json(OUT / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=("run", "report"))
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--resume", action="store_true")
    a = p.parse_args()
    if a.operation == "run":
        run(a.shard, resume=a.resume)
    else:
        report()
