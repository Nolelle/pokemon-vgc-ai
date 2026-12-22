"""Offline CPU search-budget trials with checkpointed, matched public decisions."""

import argparse
from dataclasses import dataclass
from hashlib import sha256
import inspect
import json
from pathlib import Path
from unittest.mock import patch

import torch
import numpy as np
from offline import v5_midgame as mid
from offline.v5_opening_study import choose_opening
from selfplay import v5_teacher_data as teacher
from selfplay.v5_teacher import digest, json_digest, save_json
from vgc.rl import rust_search, replica_search

OUT = Path("runs/v5_scale")
GRID = ["10x4", "16x4", "24x4", "10x8", "10x16", "16x8", "4x2"]
SOURCES = [Path(f.__file__) for f in (mid, teacher, rust_search, replica_search)] + [
    Path(__file__),
    Path("offline/v5_midgame_continue.py"),
    Path("offline/v5_opening_study.py"),
    Path("src/vgc/rl/v5_live.py"),
]


def widened(fn, field, extra):
    # Copy only these audited local functions into an isolated namespace.
    original = inspect.getsource(fn)
    guard = f"1 <= {field} <= 16"
    if original.count(guard) != 1:
        raise ValueError("Search guard changed")
    scope = {**fn.__globals__, **extra}
    exec(
        compile(original.replace(guard, f"1 <= {field} <= 24"), "<offline-world-cap>", "exec"),
        scope,
    )
    return scope[fn.__name__]


def wide_search():
    solver = widened(replica_search.search_sampled_worlds, "max_worlds", {})
    return widened(rust_search.search_public_rust, "worlds", dict(search_sampled_worlds=solver))


@dataclass(frozen=True)
class Budget:
    worlds: int
    seeds: int
    actions: int = 8
    iterations: int = 2000
    rollout_turns: int = 1


def decide(game, side, model, seed, raw, key, wide, force=False):
    w, s = map(int, key.split("x"))
    if w not in (4, 10, 16, 24) or s not in (2, 4, 8, 16):
        raise ValueError("Unknown budget")
    search = wide if w == 24 or force else rust_search.search_public_rust
    with patch.object(teacher, "search_public_rust", search):
        choice, audit = choose_opening(game, side, model, seed, Budget(w, s), raw)
    if audit["fallback"] or choice not in {str(c) for c in game.battle.legal_choices(side)}:
        raise ValueError(f"Invalid choice {key}: {audit}")
    return dict(choice=choice, confidence=max(audit["mapped"].values()), **audit)


def untimed(r):
    return {k: v for k, v in r.items() if k != "elapsed_seconds"}


def replay(worker, row, pool, team):
    side = row["side"]
    opp = pool[row["opponent"]][0]
    game = mid.PublicGame(
        worker,
        "scale-" + str(row["game_seed"]),
        [opp, team] if side else [team, opp],
        row["simulator_seed"],
        Budget(10, 4),
    )
    game.step(dict(enumerate(row["preview"])))
    for moves in row["trace"]:
        game.step({s: w for s, w in enumerate(moves) if w is not None})
    if row["obs_sha256"] != sha256(game.observation(side)[0].tobytes()).hexdigest():
        raise ValueError("Observation drift")
    return game


@torch.no_grad()
def run(seed, shard, shards, n, arms, tag, repeats):
    torch.set_num_threads(1)
    mid.readiness()
    _, pool = mid.load_pools()
    team = mid.TEAM.read_text().strip()
    if digest(mid.CHECKPOINT) != mid.LADDER_SHA256:
        raise ValueError("Wrong checkpoint")
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    wide = wide_search()
    folder = OUT / tag / str(shard)
    folder.mkdir(parents=True, exist_ok=True)
    schedule = mid.root_schedule(pool, n, mid.TARGETS, seed)[shard::shards]
    terminal_seed = seed + 100 + shard
    plan = dict(
        seed=seed,
        terminal_seed=terminal_seed,
        shards=shards,
        shard=shard,
        arms=arms,
        schedule=schedule,
        repeats=repeats,
        pool=json_digest(pool),
        team=digest(mid.TEAM),
        model=mid.LADDER_SHA256,
        sources={str(p): digest(p) for p in SOURCES},
    )
    path = folder / "plan.json"
    if path.exists() and json.loads(path.read_text()) != plan:
        raise ValueError("Plan drift")
    save_json(path, plan)
    rows, cases = [], []
    with mid.ReplicaRustWorker() as worker:
        for i, spec in enumerate(schedule):
            path = folder / f"root{i:03}.json"
            side = spec["side"]
            opp = pool[spec["opponent"]][0]
            if path.exists():
                row = json.loads(path.read_text())
                game = replay(worker, row, pool, team)
            else:
                rng = np.random.default_rng(spec["collection_seed"])
                for _ in range(10):
                    game_seed = int(rng.integers(0, 2**31))
                    game, trace = mid.collect_root(
                        worker,
                        f"scale-{game_seed}",
                        model,
                        [opp, team] if side else [team, opp],
                        game_seed,
                        side,
                        spec["target_turn"],
                        Budget(10, 4),
                    )
                    if game is not None:
                        break
                else:
                    raise ValueError("No position")
                obs = sha256(game.observation(side)[0].tobytes()).hexdigest()
                raw = mid.raw_first(game, side, model)
                searches = {}
                for key in np.random.default_rng(spec["search_seed"]).permutation(arms).tolist():
                    searches[key] = decide(game, side, model, spec["search_seed"], raw, key, wide)
                if i == 0:
                    alt = decide(game, side, model, spec["search_seed"], raw, "10x4", wide, True)
                    if untimed(alt) != untimed(searches["10x4"]):
                        raise ValueError("Modified solver parity failed")
                if obs != sha256(game.observation(side)[0].tobytes()).hexdigest():
                    raise ValueError("Search mutated observation")
                row = dict(
                    **spec,
                    **trace,
                    game_seed=game_seed,
                    obs_sha256=obs,
                    raw=raw,
                    roster=list(mid.roster(opp)),
                    searches=searches,
                    candidates=list(dict.fromkeys([raw] + [searches[k]["choice"] for k in arms])),
                )
                save_json(path, row)
            cases.append((game.battle.fork(), side, row["candidates"]))
            rows.append(row)
            game.close()
            print(
                i + 1,
                len(schedule),
                [
                    (k, round(v["elapsed_seconds"], 2), v["worlds"])
                    for k, v in row["searches"].items()
                ],
                flush=True,
            )
    save_json(folder / "roots.json", dict(rows=rows, plan=plan))
    points, replies, seeds, draws, branches = mid.continue_cases(
        model, cases, repeats, terminal_seed, 32
    )
    for i, row in enumerate(rows):
        row.update(
            terminal=points[i].tolist(),
            replies=replies[i],
            seeds=seeds[i].tolist(),
            draws=draws[i].tolist(),
        )
    save_json(folder / "results.json", dict(plan=plan, rows=rows, branches=branches))
    print("Completed", branches)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("seed", type=int)
    p.add_argument("shard", type=int)
    p.add_argument("--shards", type=int, default=4)
    p.add_argument("--teams", type=int, default=48)
    p.add_argument("--arms", nargs="+", default=GRID)
    p.add_argument("--repeats", type=int, default=24)
    a = p.parse_args()
    run(a.seed, a.shard, a.shards, a.teams, a.arms, a.tag, a.repeats)
