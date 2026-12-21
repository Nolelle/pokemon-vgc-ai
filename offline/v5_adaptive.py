"""Evaluate fixed and staged, deadline-limited decisions on matched scale trials."""

import argparse
import json
from statistics import NormalDist
from types import SimpleNamespace

import numpy as np
import torch

from offline.v52_audit import interval
from offline.v5_scale import OUT, SOURCES, decide, mid, replay, untimed, wide_search
from selfplay.v5_teacher import digest, json_digest, save_json
from vgc.rl.rust_search import select_search_action_index

BASE = "10x4"
LIMITS = (10, 15, 20, 999)


def route(row, policy, limit):
    first, *extra = policy.split("/")
    a = row["searches"][first]
    elapsed = a["elapsed_seconds"]
    if elapsed > limit:
        return row["raw"], limit, "raw"
    if extra:
        next_arm, trigger = extra
        expand = (
            a["choice"] != row["raw"]
            if trigger == "different"
            else a["confidence"] < float(trigger)
        )
        if expand:
            b = row["searches"][next_arm]
            elapsed += b["elapsed_seconds"]
            if elapsed > limit:
                return a["choice"], limit, "retained"
            return b["choice"], elapsed, "expanded"
    return a["choice"], elapsed, "first"


def evaluate(rows, policies, limit):
    groups = [tuple(r["roster"]) for r in rows]
    outcomes = [
        dict(zip(r["candidates"], np.mean(r["terminal"], axis=0), strict=True)) for r in rows
    ]
    reference = [route(r, BASE, limit)[0] for r in rows]
    result = {}
    for policy in policies:
        choices, times, stages = zip(*(route(r, policy, limit) for r in rows), strict=True)
        scores = np.array([y[c] for y, c in zip(outcomes, choices, strict=True)])
        delta = scores - np.array([y[c] for y, c in zip(outcomes, reference, strict=True)])
        diff = interval(delta, groups)
        half = NormalDist().inv_cdf(1 - 0.05 / 4) * (diff["ci95"][1] - diff["gain"]) / 1.96
        result[policy] = dict(
            score=float(scores.mean()),
            changed=sum(c != b for c, b in zip(choices, reference, strict=True)),
            diff=diff,
            adjusted=[diff["gain"] - half, diff["gain"] + half],
            seconds=float(np.mean(times)),
            p95=float(np.quantile(times, 0.95)),
            maximum=float(max(times)),
            stages={s: stages.count(s) for s in ("raw", "retained", "expanded", "first")},
        )
    return result


def check_record(row, key):
    s = row["searches"][key]
    w = int(key.split("x")[0])
    if not 0 < s["worlds"] <= w or s["fallback"] or not 0 < s["elapsed_seconds"] < 1000:
        raise ValueError("Incomplete search")
    mapped = s["mapped"]
    p = list(mapped.values())
    if not np.isclose(sum(p), 1) or min(p) < 0 or max(p) != s["confidence"]:
        raise ValueError("Broken strategy")
    rng = np.random.default_rng(row["search_seed"])
    rng.integers(0, 2**31)
    choice = list(mapped)[select_search_action_index(SimpleNamespace(probabilities=p), rng)]
    if choice != s["choice"] or choice not in row["candidates"]:
        raise ValueError("Choice drift")


@torch.no_grad()
def load(tag):
    torch.set_num_threads(1)
    mid.readiness()
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    _, pool = mid.load_pools()
    team = mid.TEAM.read_text().strip()
    wide = wide_search()
    rows = []
    folder = OUT / tag
    ref = json.loads((folder / "0/plan.json").read_text())
    n = len(ref["schedule"]) * ref["shards"] // 4
    schedule = mid.root_schedule(pool, n, mid.TARGETS, ref["seed"])
    with mid.ReplicaRustWorker() as worker:
        for shard in range(ref["shards"]):
            base = folder / str(shard)
            before = json.loads((base / "roots.json").read_text())
            after = json.loads((base / "results.json").read_text())
            plan = json.loads((base / "plan.json").read_text())
            specs = schedule[shard :: ref["shards"]]
            if (
                not plan
                == before["plan"]
                == after["plan"]
                == dict(ref, shard=shard, schedule=specs, terminal_seed=ref["seed"] + 100 + shard)
            ):
                raise ValueError("Schedule drift")
            if (
                plan["sources"] != {str(p): digest(p) for p in SOURCES}
                or plan["pool"] != json_digest(pool)
                or plan["team"] != digest(mid.TEAM)
                or plan["model"] != digest(mid.CHECKPOINT)
            ):
                raise ValueError("Inputs changed")
            rng = np.random.default_rng(plan["terminal_seed"])
            shape = (len(specs), plan["repeats"])
            seeds = rng.integers(1, 65536, (*shape, 4)).tolist()
            draws = rng.integers(0, 2**63, shape).tolist()
            branches = 0
            for i, (spec, original, r) in enumerate(
                zip(specs, before["rows"], after["rows"], strict=True)
            ):
                if (
                    any(r[k] != v for k, v in [*original.items(), *spec.items()])
                    or seeds[i] != r["seeds"]
                    or draws[i] != r["draws"]
                ):
                    raise ValueError("Draw or choice drift")
                p = np.asarray(r["terminal"])
                if (
                    p.shape != (plan["repeats"], len(r["candidates"]))
                    or not np.isin(p, [0, 0.5, 1]).all()
                ):
                    raise ValueError("Outcomes invalid")
                branches += p.size
                game = replay(worker, r, pool, team)
                try:
                    if (
                        r["roster"] != list(mid.roster(pool[spec["opponent"]][0]))
                        or mid.raw_first(game, r["side"], model) != r["raw"]
                    ):
                        raise ValueError("Wrong policy or roster")
                    if not set(r["candidates"]) <= {
                        str(a) for a in game.battle.legal_choices(r["side"])
                    }:
                        raise ValueError("Illegal move")
                    for key in plan["arms"]:
                        check_record(r, key)
                    if i == 0:
                        key = plan["arms"][shard % len(plan["arms"])]
                        check = decide(
                            game, r["side"], model, r["search_seed"], r["raw"], key, wide
                        )
                        if untimed(check) != untimed(r["searches"][key]):
                            raise ValueError("Replay mismatch")
                finally:
                    game.close()
                rows.append(r)
            if after["branches"] != branches:
                raise ValueError("Branch count drift")
    if len(set(r["game_seed"] for r in rows)) != len(rows):
        raise ValueError("Repeated games")
    return rows, ref["arms"]


def report(tag):
    rows, arms = load(tag)
    if tag == "screen":
        policies = arms + [
            f"{a}/{b}/{t}"
            for a in ["4x2", BASE]
            for b in arms
            if b not in ("4x2", a)
            for t in ("0.6", "0.9", "0.99", "different", "1.01")
        ]
    else:
        selection = json.loads((OUT / "screen/selection.json").read_text())
        if set(selection["games"]) & {r["game_seed"] for r in rows}:
            raise ValueError("Selection overlap")
        policies = list(dict.fromkeys([*arms, *selection["policies"]]))
    result = {str(limit): evaluate(rows, policies, limit) for limit in LIMITS}
    result["counts"] = dict(
        positions=len(rows), branches=sum(len(r["terminal"]) * len(r["candidates"]) for r in rows)
    )
    result["worlds"] = {k: float(np.mean([r["searches"][k]["worlds"] for r in rows])) for k in arms}
    if tag == "screen":

        def choose(keys):
            return max(keys, key=lambda k: (result["10"][k]["score"], -result["10"][k]["seconds"]))

        picked = [choose([a for a in arms if a != BASE]), choose([a for a in policies if "/" in a])]
        save_json(
            OUT / tag / "selection.json",
            dict(policies=picked, games=[r["game_seed"] for r in rows]),
        )
        print("Selected", picked)
    else:
        picked = selection["policies"]
    save_json(OUT / tag / "summary.json", result)
    print(result["counts"], result["worlds"])
    for limit in ("10", "999"):
        for k in dict.fromkeys(arms + picked):
            v = result[limit][k]
            print(
                limit,
                k,
                "%.3f%%" % (100 * v["score"]),
                np.round(np.array(v["diff"]["ci95"]) * 100, 3),
                round(v["seconds"], 2),
                round(v["p95"], 2),
                v["stages"],
            )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("tag")
    report(parser.parse_args().tag)
