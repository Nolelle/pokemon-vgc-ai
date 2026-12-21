"""Test the frozen nonlinear reranker at the 10x4 ladder search budget."""

import argparse
from collections import defaultdict
import json
from pathlib import Path
import time

import numpy as np
import torch

from offline import v5_scale as scale
from offline.v52_audit import interval
from offline.v52_continue import _check_fork
from offline.v5_midgame_search import run_search, fit_forecasts, forecast
from offline.v5_rerank import (
    OUT as RERANK,
    make_row,
    loaded,
    predict,
    decision,
    TRAIN,
    TRAIN_SEEDS,
    PROBE,
    PROBE_SEEDS,
)
from selfplay.v5_teacher import digest, json_digest, save_json

OUT = RERANK / "ladder"
PANELS = ("repeat2", "confirm")
REPEATS = 32
TERMINAL_SEEDS = {"repeat2": 62026019, "confirm": 63026019}
MODEL = RERANK / "model.json"


def read(path):
    return json.loads(path.read_text())


def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_parity(reference, captured):
    require(
        reference["choice"] == captured["choice"]
        and reference["fallback"] == captured["fallback"]
        and reference["value"] == captured["value"]
        and reference["candidate_actions"] == captured["actions"]
        and reference["worlds"] == len(captured["worlds"]),
        "Incumbent capture drift",
    )
    np.testing.assert_array_equal(reference["candidate_probs"], captured["probabilities"])
    mapped = defaultdict(float)
    for action, p in zip(captured["mapped_actions"], captured["probabilities"], strict=True):
        if p > 0:
            require(action is not None, "Unmapped positive solver mass")
            mapped[action] += p
    require(dict(mapped) == reference["mapped"], "Mapped strategy drift")


def source_rows(panel, pool):
    folder = scale.OUT / panel
    ref = read(folder / "0/plan.json")
    schedule = scale.mid.root_schedule(pool, 48, scale.mid.TARGETS, ref["seed"])
    rows = []
    paths = []
    for shard in range(4):
        p = folder / str(shard)
        before = read(p / "roots.json")
        plan = read(p / "plan.json")
        require(
            plan
            == before["plan"]
            == dict(
                ref,
                shard=shard,
                schedule=schedule[shard::4],
                terminal_seed=ref["seed"] + 100 + shard,
            ),
            "Saved source plan drift",
        )
        require(
            plan["pool"] == json_digest(pool)
            and plan["team"] == digest(scale.mid.TEAM)
            and plan["model"] == digest(scale.mid.CHECKPOINT),
            "Saved source input drift",
        )
        for path, expected in plan["sources"].items():
            require(digest(path) == expected, f"Saved source code drift: {path}")
        for i, (spec, row) in enumerate(zip(schedule[shard::4], before["rows"], strict=True)):
            require(all(row[k] == v for k, v in spec.items()), "Source schedule drift")
            require(row == read(p / f"root{i:03}.json"), "Source root artifact drift")
            rows.append(row)
        paths.extend([p / "roots.json", p / "plan.json"])
    require(
        len(rows) == 192 and len({r["game_seed"] for r in rows}) == 192, "Incomplete source panel"
    )
    return rows, paths


def freeze(path, value):
    if path.exists():
        require(read(path) == value, f"Frozen artifact changed: {path}")
    else:
        save_json(path, value)


def prepare_plan(pool):
    model = read(MODEL)
    require(
        model["primary"]["model"] == "nonlinear_pairwise" and model["primary"]["gate"] == 0,
        "Unexpected frozen primary",
    )
    for path, expected in model["sources"].items():
        require(digest(path) == expected, f"Frozen model source drift: {path}")
    roots = {}
    sources = []
    for name in PANELS:
        r, paths = source_rows(name, pool)
        roots[name] = r
        sources.extend(paths)
    seen = set()
    old_obs = set()
    for directory, seeds in ((TRAIN, TRAIN_SEEDS), (PROBE, PROBE_SEEDS)):
        for seed in seeds:
            path = directory / str(seed) / "roots.json"
            old = read(path)["rows"]
            seen.update(r["game_seed"] for r in old)
            old_obs.update(r["obs_sha256"] for r in old)
            sources.append(path)
    for panel, rows in roots.items():
        for row in rows:
            require(row["game_seed"] not in seen, "Reused training, probe or source game")
            seen.add(row["game_seed"])
    sources.extend(
        [
            Path(__file__),
            MODEL,
            Path("offline/v5_rerank.py"),
            Path("offline/v5_midgame_search.py"),
            Path("offline/v5_scale.py"),
            Path("offline/v5_midgame_continue.py"),
            Path("runs/v5_switch_study/rows.json"),
        ]
    )
    plan = dict(
        panels=list(PANELS),
        budget=dict(worlds=10, seeds=4, actions=8, iterations=2000, rollout_turns=1),
        repeats=REPEATS,
        terminal_seeds=TERMINAL_SEEDS,
        primary=model["primary"],
        checkpoint=digest(scale.mid.CHECKPOINT),
        sources={str(path): digest(path) for path in sources},
        model_sha256=digest(MODEL),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    freeze(OUT / "plan.json", plan)
    return model, roots, old_obs, plan


@torch.no_grad()
def capture_panel(name, source, worker, policy, model, net, pool, team, fit, plan):
    out = OUT / name
    out.mkdir(exist_ok=True)
    rows = []
    timed_rosters = set()
    for i, original in enumerate(source):
        path = out / f"root_{i:03}.json"
        key = tuple(original["roster"])
        timing_sample = key not in timed_rosters and len(timed_rosters) < 24
        if timing_sample:
            timed_rosters.add(key)
        game = scale.replay(worker, original, pool, team)
        try:
            side = original["side"]
            require(
                scale.mid.raw_first(game, side, policy) == original["raw"]
                and list(scale.mid.roster(pool[original["opponent"]][0])) == original["roster"],
                "Source raw action or roster drift",
            )
            if path.exists():
                row = read(path)
                require(
                    row["source_hash"] == json_digest(original)
                    and row["model_hash"] == plan["model_sha256"],
                    "Resumed choice drift",
                )
                check_parity(original["searches"]["10x4"], row["searches"]["incumbent"])
                rows.append(row)
                continue
            root = game.battle.fork()
            obs = game.observation(side)[0].copy()
            # Alternate order for the timed paired control to reduce warm-cache bias.
            reference_seconds = None
            if timing_sample and len(timed_rosters) % 2:
                base, audit = scale.choose_opening(
                    game,
                    side,
                    policy,
                    original["search_seed"],
                    scale.Budget(10, 4),
                    original["raw"],
                )
                check_unwrapped(original["searches"]["10x4"], base, audit)
                reference_seconds = audit["elapsed_seconds"]
            started = time.perf_counter()
            predictions = forecast(game, side, policy, fit)
            forecast_seconds = time.perf_counter() - started
            started = time.perf_counter()
            record = run_search(game, side, policy, original["search_seed"], original["raw"])
            capture_seconds = time.perf_counter() - started
            check_parity(original["searches"]["10x4"], record)
            candidate = list(
                dict.fromkeys(
                    [original["raw"], *[w for w in record["mapped_actions"] if w is not None]]
                )
            )
            row = {k: v for k, v in original.items() if k not in ("searches", "candidates")}
            row.update(
                source_hash=json_digest(original),
                model_hash=plan["model_sha256"],
                predictions=predictions,
                searches={"incumbent": record},
                candidates=candidate,
            )
            started = time.perf_counter()
            public = make_row(row)
            scores = predict(public, model, net)
            selected = decision(public, scores, 0)
            ranking_seconds = time.perf_counter() - started
            row["rank_scores"] = list(map(float, scores))
            row["rank_actions"] = public["actions"]
            row["choices"] = dict(incumbent=record["choice"], rerank=selected)
            row["candidates"] = list(dict.fromkeys(row["choices"].values()))
            require(
                set(row["candidates"]) <= {str(w) for w in root.legal_choices(side)},
                "Illegal frozen decision",
            )
            if timing_sample and reference_seconds is None:
                base, audit = scale.choose_opening(
                    game,
                    side,
                    policy,
                    original["search_seed"],
                    scale.Budget(10, 4),
                    original["raw"],
                )
                check_unwrapped(original["searches"]["10x4"], base, audit)
                reference_seconds = audit["elapsed_seconds"]
            _check_fork(root, game.battle)
            np.testing.assert_array_equal(obs, game.observation(side)[0])
            row["timing"] = dict(
                capture=capture_seconds,
                forecast=forecast_seconds,
                rank=ranking_seconds,
                reference=reference_seconds,
            )
            save_json(path, row)
            rows.append(row)
        finally:
            game.close()
        if (i + 1) % 12 == 0 or i + 1 == len(source):
            print(
                name,
                "capture",
                i + 1,
                len(source),
                "changed",
                sum(r["choices"]["incumbent"] != r["choices"]["rerank"] for r in rows),
                flush=True,
            )
    freeze(out / "roots.json", dict(plan_sha256=digest(OUT / "plan.json"), rows=rows))
    return rows


def check_unwrapped(reference, choice, audit):
    require(
        choice == reference["choice"]
        and all(
            audit[k] == reference[k]
            for k in (
                "worlds",
                "value",
                "candidate_actions",
                "candidate_probs",
                "fallback",
                "mapped",
            )
        ),
        "Unwrapped reference parity drift",
    )


@torch.no_grad()
def continue_panel(name, rows, source, worker, policy, pool, team):
    folder = OUT / name
    path = folder / "results.json"
    if path.exists():
        return load_result(name, rows, source)
    cases = []
    for original, row in zip(source, rows, strict=True):
        game = scale.replay(worker, original, pool, team)
        try:
            cases.append((game.battle.fork(), row["side"], row["candidates"]))
        finally:
            game.close()
    terminal, replies, seeds, draws, branches = scale.mid.continue_cases(
        policy, cases, REPEATS, TERMINAL_SEEDS[name], 32
    )
    save_json(
        path,
        dict(
            roots_sha256=digest(folder / "roots.json"),
            terminal_seed=TERMINAL_SEEDS[name],
            repeats=REPEATS,
            branches=branches,
            rows=[
                dict(
                    game_seed=r["game_seed"],
                    terminal=t.tolist(),
                    replies=p,
                    seeds=s.tolist(),
                    draws=d.tolist(),
                )
                for r, t, p, s, d in zip(rows, terminal, replies, seeds, draws, strict=True)
            ],
        ),
    )
    return load_result(name, rows, source)


def load_result(name, rows, source):
    folder = OUT / name
    result = read(folder / "results.json")
    require(
        result["roots_sha256"] == digest(folder / "roots.json")
        and result["terminal_seed"] == TERMINAL_SEEDS[name]
        and result["repeats"] == REPEATS,
        "New outcome plan drift",
    )
    rng = np.random.default_rng(TERMINAL_SEEDS[name])
    total = len(rows) * REPEATS
    s = rng.integers(1, 65536, (total, 4)).reshape(len(rows), REPEATS, 4)
    d = rng.integers(0, 2**63, total).reshape(len(rows), REPEATS)
    # Confirm the fresh draws are distinct from every prior continuation on these roots.
    old = {}
    for shard in range(4):
        old_result = read(scale.OUT / name / str(shard) / "results.json")
        for r in old_result["rows"]:
            old[r["game_seed"]] = (set(map(tuple, r["seeds"])), set(r["draws"]))
    branches = 0
    output = []
    for i, (row, r, original) in enumerate(zip(rows, result["rows"], source, strict=True)):
        require(
            row["game_seed"] == r["game_seed"] == original["game_seed"], "Terminal/game mismatch"
        )
        require(
            r["seeds"] == s[i].tolist()
            and r["draws"] == d[i].tolist()
            and len(r["replies"]) == REPEATS,
            "Terminal RNG drift",
        )
        old_s, old_d = old[r["game_seed"]]
        require(
            not (set(map(tuple, r["seeds"])) & old_s) and not (set(r["draws"]) & old_d),
            "Reused prior draws",
        )
        points = np.asarray(r["terminal"])
        require(
            points.shape == (REPEATS, len(row["candidates"]))
            and np.isin(points, [0, 0.5, 1]).all(),
            "Malformed terminal outcomes",
        )
        branches += points.size
        output.append(dict(row, terminal=r["terminal"]))
    require(branches == result["branches"], "Terminal branch count drift")
    return output


def distribution(values):
    a = np.array(values)
    return dict(
        n=len(a),
        mean=float(a.mean()),
        median=float(np.median(a)),
        p95=float(np.percentile(a, 95)),
        maximum=float(a.max()),
    )


def summary(rows):
    groups = [tuple(r["roster"]) for r in rows]
    y = []
    for r in rows:
        outcomes = dict(zip(r["candidates"], np.mean(r["terminal"], axis=0), strict=True))
        y.append([outcomes[r["choices"][k]] for k in ("incumbent", "rerank")])
    y = np.array(y)
    changed = sum(r["choices"]["incumbent"] != r["choices"]["rerank"] for r in rows)
    timed = [r for r in rows if r["timing"]["reference"] is not None]
    return dict(
        roots=len(rows),
        branches=sum(len(r["candidates"]) * REPEATS for r in rows),
        changed=changed,
        incumbent=float(y[:, 0].mean()),
        rerank=float(y[:, 1].mean()),
        gain=interval(y[:, 1] - y[:, 0], groups),
        timing={
            **{
                k: distribution([r["timing"][k] for r in rows])
                for k in ("capture", "forecast", "rank")
            },
            "capture_plus_rerank": distribution(
                [sum(r["timing"][k] for k in ("capture", "forecast", "rank")) for r in rows]
            ),
            "reference": distribution([r["timing"]["reference"] for r in timed]) if timed else None,
            "paired_capture_overhead": distribution(
                [r["timing"]["capture"] - r["timing"]["reference"] for r in timed]
            )
            if timed
            else None,
        },
        deadline_counts={
            str(cap): sum(
                sum(r["timing"][k] for k in ("capture", "forecast", "rank")) > cap for r in rows
            )
            for cap in (10, 11.6, 15)
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.parse_args()
    torch.set_num_threads(1)
    scale.mid.readiness()
    _, pool = scale.mid.load_pools()
    team = scale.mid.TEAM.read_text().strip()
    policy = scale.mid.load_live_rust_policy(
        scale.mid.CHECKPOINT, device="cpu", auto_expand_dex=False
    )
    frozen, source, old_obs, plan = prepare_plan(pool)
    model = frozen["models"][frozen["primary"]["model"]]
    net = loaded(model)
    fit = fit_forecasts(scale.mid.LADDER_SHA256)
    captured = {}
    results = {}
    # All panels' decisions are checkpointed and frozen before reading any fresh outcomes.
    with scale.mid.ReplicaRustWorker() as worker:
        for name in PANELS:
            captured[name] = capture_panel(
                name, source[name], worker, policy, model, net, pool, team, fit, plan
            )
        for name in PANELS:
            results[name] = continue_panel(
                name, captured[name], source[name], worker, policy, pool, team
            )
            panel_result = summary(results[name])
            save_json(OUT / name / "summary.json", panel_result)
            print(name, "completed", panel_result["gain"], flush=True)
    rows = [r for panel in results.values() for r in panel]
    unseen = []
    for row in rows:
        if row["obs_sha256"] not in old_obs:
            unseen.append(row)
            old_obs.add(row["obs_sha256"])
    result = dict(
        panels={k: summary(v) for k, v in results.items()},
        pooled=summary(rows),
        unseen=summary(unseen),
    )
    save_json(OUT / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
