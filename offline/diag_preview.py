"""Diagnosis step 1: can offline picks be trusted, and would another pick win more?

  trust    play the usual pick against rebuilt opponents and compare with ranked results
  screen   all 90 picks in quick games, then the ten best again on fresh games
  confirm  usual pick, best screened pick and preview search, in full-search games
Runs resume. At most four single-threaded workers.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from dataclasses import astuple
import json
from multiprocessing import get_context
import os
import time

import numpy as np
import torch

from offline import diag_games as dg
from offline import diag_rosters as dr
from offline.v5_opening_study import CHECKPOINT, LADDER_SHA256, TEAM
from selfplay.v5_rollouts import readiness
from selfplay.v5_teacher import digest, json_digest, load_parent, save_json

OUT = dr.OUT
SEED = 20261222
WORKERS = 4
QUICK, FULL = 200, 20
SCREEN, SECOND, FINALISTS, CONFIRM = 64, 256, 10, 40
STAR = ("gholdengo", "staraptor")
THRESHOLDS = dict(
    weak_gap=0.15, rank_correlation=0.5, star_win_rate_max=0.25, star_froslass_t1_min=0.80
)


def recorded_firsts(rosters):
    """Real first-turn actions from the earlier half, aligned with each roster's openings."""
    groups = dr.frequent()
    out = []
    for r in rosters:
        games = groups[tuple(r["forms"])]
        known = [g for g in games[: len(games) // 2] if g["opening"]]
        if len(known) != len(r["openings"]):
            raise ValueError("Openings and recorded games differ")
        out.append([dg.recorded_first(g["messages"], g["side"]) for g in known])
    return out


def scenarios(roster, count, seed, versions, openings, firsts=None):
    """Paired conditions, independent of our pick: opponent details, opening, seat, chance."""
    rng = np.random.default_rng(seed)
    rows = []
    for i in range(count):
        n = int(rng.integers(len(openings)))
        rows.append(
            dict(
                theirs=roster["versions"][versions[i % len(versions)]],
                foe=tuple(openings[n]),
                foe_first=firsts[n] if firsts else None,
                seat=(i // len(versions)) % 2,
                seed=tuple(map(int, rng.integers(1, 65536, 4))),
                draw_seed=int(rng.integers(0, 2**31)),
            )
        )
    return rows


def spec_for(pick, scene):
    return dg.Spec(ours=TEAM.read_text().strip(), pick=pick, **scene)


_MODEL = None


def _init():
    global _MODEL
    os.nice(5)
    torch.set_num_threads(1)
    if digest(CHECKPOINT) != LADDER_SHA256:
        raise ValueError("Ranked checkpoint changed")
    _MODEL = load_parent(CHECKPOINT)


def _quick(batch):
    results = dg.play_fast(_MODEL, [spec for _, spec in batch])
    return [dict(key=k, **r) for (k, _), r in zip(batch, results, strict=True)]


def _full(batch):
    from vgc.rl.replica_engine import ReplicaRustWorker

    with ReplicaRustWorker() as worker:
        return [
            dict(key=k, **dg.play_full(worker, _MODEL, spec, "-".join(map(str, k))))
            for k, spec in batch
        ]


def run(name, tasks, mode, batch):
    """Resume a frozen list of (key, Spec). One JSON line per finished game."""
    path = OUT / f"{name}.jsonl"
    plan_path = OUT / f"{name}.plan.json"
    plan = dict(
        tasks=json_digest([[list(k), list(astuple(s))] for k, s in tasks]),
        count=len(tasks),
        mode=mode,
        checkpoint=LADDER_SHA256,
        code={p: digest(p) for p in ("offline/diag_games.py", "src/vgc/rl/rust_search.py")},
        thresholds=THRESHOLDS,
    )
    if plan_path.exists():
        if json.loads(plan_path.read_text()) != plan:
            raise ValueError(f"{name}: inputs changed since this run began")
    else:
        save_json(plan_path, plan)
    done = {}
    if path.exists():
        for line in path.read_text().splitlines():
            row = json.loads(line)
            done[tuple(row["key"])] = row
    todo = [t for t in tasks if t[0] not in done]
    batches = [todo[i : i + batch] for i in range(0, len(todo), batch)]
    started = time.monotonic()
    if batches:
        with get_context("spawn").Pool(WORKERS, _init) as workers, path.open("a") as stream:
            call = _quick if mode == "quick" else _full
            for n, rows in enumerate(workers.imap_unordered(call, batches), 1):
                for row in rows:
                    done[tuple(row["key"])] = row
                    stream.write(json.dumps(row) + "\n")
                stream.flush()
                if n % max(1, len(batches) // 20) == 0 or n == len(batches):
                    rate = (len(done) - len(tasks) + len(todo)) / (time.monotonic() - started)
                    print(f"{name} {len(done)}/{len(tasks)} {rate:.1f}/s", flush=True)
    if len(done) != len(tasks):
        raise ValueError(f"{name}: incomplete")
    return done


def ranks(x):
    x = np.asarray(x, dtype=float)
    order = x.argsort()
    out = np.empty(len(x))
    out[order] = np.arange(len(x))
    for value in np.unique(x):
        out[x == value] = out[x == value].mean()
    return out


def rank_correlation(a, b):
    return float(np.corrcoef(ranks(a), ranks(b))[0, 1])


def team_interval(values, draws=20000):
    """Mean over opposing teams, resampling teams."""
    v = np.asarray(values, dtype=float)
    means = np.random.default_rng(7).choice(v, (draws, len(v))).mean(1)
    return [float(v.mean()), *map(float, np.quantile(means, [0.025, 0.975]))]


def trust_tasks(rosters, count, seed):
    tasks, firsts = [], recorded_firsts(rosters)
    for r, roster in enumerate(rosters):
        for i, scene in enumerate(
            scenarios(roster, count, [seed, r], range(dr.VERSIONS), roster["openings"], firsts[r])
        ):
            tasks.append(((r, i), spec_for(roster["pick"], scene)))
    return tasks


def trust_summary(rosters, tasks, done):
    points = defaultdict(list)
    star = []
    worst = next(i for i, r in enumerate(rosters) if {*STAR, "sinistcha"} <= set(r["forms"]))
    for key, spec in tasks:
        points[key[0]].append(done[key]["points"])
        if key[0] == worst and tuple(sorted(spec.foe[:2])) == STAR:
            star.append((done[key]["points"], "Froslass" in done[key]["own_t1"]))
    rate = [float(np.mean(points[i])) for i in range(len(rosters))]
    weak = np.array([r["weak"] for r in rosters])
    late = [r["late_wins"] / r["late_games"] for r in rosters]
    offline = np.array(rate)
    win, faint = np.mean(star, axis=0) if star else (np.nan, np.nan)
    return dict(
        offline=rate,
        ranked_late=late,
        weak_mean=float(offline[weak].mean()),
        other_mean=float(offline[~weak].mean()),
        weak_gap=float(offline[~weak].mean() - offline[weak].mean()),
        rank_correlation=rank_correlation(rate, late),
        rank_correlation_all_games=rank_correlation(
            rate, [r["wins"] / r["games"] for r in rosters]
        ),
        star_games=len(star),
        star_win_rate=float(win),
        star_froslass_t1=float(faint),
    )


def verdict(s):
    return dict(
        weak_gap=s["weak_gap"] >= THRESHOLDS["weak_gap"],
        rank_correlation=s["rank_correlation"] >= THRESHOLDS["rank_correlation"],
        star=s["star_win_rate"] <= THRESHOLDS["star_win_rate_max"]
        and s["star_froslass_t1"] >= THRESHOLDS["star_froslass_t1_min"],
    )


def trust(rosters, quick_only=False):
    out = {}
    for name, count, mode, batch in (("quick", QUICK, "quick", 50), ("full", FULL, "full", 2)):
        if mode == "full" and quick_only:
            continue
        tasks = trust_tasks(rosters, count, SEED + (mode == "full"))
        done = run(f"trust_{name}", tasks, mode, batch)
        out[name] = trust_summary(rosters, tasks, done)
        out[name]["passed"] = verdict(out[name])
    save_json(OUT / "trust.json", out)
    for name, s in out.items():
        print(name, json.dumps({k: v for k, v in s.items() if k not in ("offline", "ranked_late")}))
        for r, off, late in zip(rosters, s["offline"], s["ranked_late"], strict=True):
            print(
                f"  offline {off:.2f} ranked {r['wins'] / r['games']:.2f} later half {late:.2f} "
                f"n={r['games']} {'WEAK' if r['weak'] else '    '} {','.join(r['forms'])}"
            )
    return out


def all_picks():
    model = load_parent(CHECKPOINT)
    return ["".join(str(i + 1) for i in row) for row in model.preview_orders.tolist()]


def screen(rosters):
    picks = all_picks()
    tasks = []
    for r, roster in enumerate(rosters):
        scenes = scenarios(
            roster, SCREEN, [SEED + 2, r], range(3), roster["openings"] + roster["late_openings"]
        )
        tasks += [
            ((r, p, i), spec_for(pick, s))
            for i, s in enumerate(scenes)
            for p, pick in enumerate(picks)
        ]
    done = run("screen", tasks, "quick", 90)
    first = np.zeros((len(rosters), len(picks)))
    for (r, p, _), row in done.items():
        first[r, p] += row["points"] / SCREEN
    tasks = []
    finalists = []
    for r, roster in enumerate(rosters):
        top = [picks[p] for p in np.argsort(-first[r], kind="stable")[:FINALISTS]]
        top = list(dict.fromkeys([*top, roster["pick"]]))
        finalists.append(top)
        scenes = scenarios(
            roster, SECOND, [SEED + 3, r], range(3), roster["openings"] + roster["late_openings"]
        )
        tasks += [((r, pick, i), spec_for(pick, s)) for i, s in enumerate(scenes) for pick in top]
    done = run("screen_second", tasks, "quick", 88)
    second = defaultdict(float)
    for (r, pick, _), row in done.items():
        second[r, pick] += row["points"] / SECOND
    result = []
    for r, roster in enumerate(rosters):
        best = max(finalists[r], key=lambda p: second[r, p])
        result.append(
            dict(
                roster=r,
                usual=roster["pick"],
                usual_score=second[r, roster["pick"]],
                best=best,
                best_score=second[r, best],
                first=dict(zip(picks, first[r].tolist(), strict=True)),
                second={p: second[r, p] for p in finalists[r]},
            )
        )
    save_json(OUT / "screen.json", result)
    for row in result:
        r = rosters[row["roster"]]
        print(
            f"{'WEAK' if r['weak'] else '    '} usual {row['usual']} {row['usual_score']:.2f} "
            f"best {row['best']} {row['best_score']:.2f} {','.join(r['forms'])}"
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("step", choices=("trust", "trust-quick", "screen"))
    args = parser.parse_args()
    readiness()
    rosters = dr.load("rosters_fitted.json")
    if args.step == "screen":
        screen(rosters)
    else:
        trust(rosters, args.step == "trust-quick")


if __name__ == "__main__":
    main()
