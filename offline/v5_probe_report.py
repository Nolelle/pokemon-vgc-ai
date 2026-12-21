"""Replay public inputs, check matched decisions and summarize search budgets."""

from dataclasses import asdict
from hashlib import sha256
from itertools import combinations
import json
from types import SimpleNamespace

import numpy as np
import torch

from offline.v52_audit import interval
from offline.v5_midgame_report import require
from offline.v5_midgame_search import solver_rows
from offline.v5_opening_study import choose_opening
from offline.v5_probe import ARMS, OUT, SEEDS, SOURCES, budget, compare, mid
from selfplay.v5_teacher import digest, json_digest, save_json
from vgc.rl.rust_search import select_search_action_index


def validate(row, name):
    record = row["searches"][name]
    compare(row["searches"]["incumbent"], record, name)
    require(record["budget"] == asdict(budget(name)) and record["mode"] == name, "Budget drift")
    worlds = record["worlds"]
    proxy = SimpleNamespace(
        actions=record["actions"], opponent_probabilities=[w["strategy"] for w in worlds]
    )
    require(len(worlds) > 0 and len(worlds) <= budget(name).worlds, "Invalid world count")
    for rule, values in solver_rows(proxy, worlds, record["worst_case_weight"]).items():
        np.testing.assert_array_equal(values, record["values"][rule])
    mapped = {}
    for action, p in zip(record["mapped_actions"], record["probabilities"], strict=True):
        require(p >= 0, "Negative probability")
        if p > 0 and not record["fallback"]:
            require(action is not None, "Unmapped action")
            mapped[action] = mapped.get(action, 0) + p
    choice = row["raw"]
    if not record["fallback"]:
        require(np.isclose(sum(mapped.values()), 1), "Invalid probability mass")
        rng = np.random.default_rng(row["search_seed"])
        rng.integers(0, 2**31)
        choice = list(mapped)[
            select_search_action_index(SimpleNamespace(probabilities=list(mapped.values())), rng)
        ]
    require(choice == record["choice"] and choice in row["candidates"], "Decision drift")


def verify(seed, model, pool):
    folder = OUT / str(seed)
    data = json.loads((folder / "results.json").read_text())
    before = json.loads((folder / "roots.json").read_text())
    plan = json.loads((folder / "plan.json").read_text())
    require(plan == before["plan"] == data["plan"], "Plan drift")
    require(plan["sources"] == {str(p): digest(p) for p in SOURCES}, "Code changed")
    require(
        plan["seed"] == seed and plan["terminal_seed"] == seed + 1 and plan["repeats"] == 12,
        "Draw drift",
    )
    require(
        plan["checkpoint_sha256"] == digest(mid.CHECKPOINT) == mid.LADDER_SHA256
        and plan["pool_sha256"] == json_digest(pool)
        and plan["team_sha256"] == digest(mid.TEAM),
        "Input drift",
    )
    specs = mid.root_schedule(pool, 48, mid.TARGETS, seed)
    require(specs == plan["schedule"], "Schedule drift")
    rng = np.random.default_rng(seed + 1)
    seeds = rng.integers(1, 65536, (192, 12, 4)).tolist()
    draws = rng.integers(0, 2**63, (192, 12)).tolist()
    team = mid.TEAM.read_text().strip()
    branches = 0
    with mid.ReplicaRustWorker() as worker:
        for i, (spec, old, row) in enumerate(zip(specs, before["rows"], data["rows"], strict=True)):
            require(
                all(row[k] == v for k, v in old.items())
                and all(row[k] == v for k, v in spec.items()),
                "Root drift",
            )
            require(
                row["terminal_simulator_seeds"] == seeds[i]
                and row["terminal_action_seeds"] == draws[i],
                "Randomness drift",
            )
            candidates = row["candidates"]
            p = np.asarray(row["terminal"])
            require(
                p.shape == (12, len(candidates)) and np.isin(p, [0, 0.5, 1]).all(),
                "Missing outcomes",
            )
            branches += p.size
            for name in ARMS:
                validate(row, name)
            side = row["side"]
            opp = pool[row["opponent"]][0]
            require(list(mid.roster(opp)) == row["roster"], "Roster drift")
            game = mid.PublicGame(
                worker,
                f"probe-check-{seed}-{i}",
                [opp, team] if side else [team, opp],
                row["simulator_seed"],
                budget("incumbent"),
            )
            try:
                game.step(dict(enumerate(row["preview"])))
                for moves in row["trace"]:
                    game.step({s: w for s, w in enumerate(moves) if w is not None})
                require(
                    sha256(game.observation(side)[0].tobytes()).hexdigest() == row["obs_sha256"]
                    and mid.raw_first(game, side, model) == row["raw"],
                    "Observation drift",
                )
                require(
                    len(set(candidates)) == len(candidates)
                    and set(candidates) <= {str(a) for a in game.battle.legal_choices(side)},
                    "Invalid candidate list",
                )
                if i % 96 == 0:
                    for name in ARMS:
                        choice, audit = choose_opening(
                            game, side, model, row["search_seed"], budget(name), row["raw"]
                        )
                        record = row["searches"][name]
                        require(
                            choice == record["choice"]
                            and audit["candidate_actions"] == record["actions"],
                            "Unwrapped search drift",
                        )
                        np.testing.assert_array_equal(
                            audit["candidate_probs"], record["probabilities"]
                        )
            finally:
                game.close()
    require(branches == data["distinct_terminal_branches"], "Branch mismatch")
    print("Verified", seed, branches, flush=True)
    return data["rows"]


def summary(rows):
    groups = [tuple(r["roster"]) for r in rows]
    outcomes = [
        dict(zip(r["candidates"], np.mean(r["terminal"], axis=0), strict=True)) for r in rows
    ]
    base = [r["searches"]["incumbent"] for r in rows]
    result = {}
    for name in ARMS:
        records = [r["searches"][name] for r in rows]
        gains = []
        matched = []
        matches = total = changed = 0
        scores = []
        for i, (s, b, y) in enumerate(zip(records, base, outcomes, strict=True)):
            scores.append(y[s["choice"]])
            gains.append(scores[-1] - y[b["choice"]])
            changed += s["choice"] != b["choice"]
            if s["mapped_actions"] == b["mapped_actions"]:
                matched.append(i)
            values = dict(zip(s["mapped_actions"], s["values"]["equilibrium"], strict=True))
            for a, c in combinations(set(values) & set(y), 2):
                sign = (values[a] - values[c]) * (y[a] - y[c])
                total += int(sign != 0)
                matches += int(sign > 0)
        diff = interval(gains, groups)
        half = (diff["ci95"][1] - diff["gain"]) * 2.575829 / 1.96
        result[name] = dict(
            score=float(np.mean(scores)),
            changed=changed,
            difference=diff,
            adjusted=[diff["gain"] - half, diff["gain"] + half],
            matched=interval([gains[i] for i in matched], [groups[i] for i in matched]),
            mean_worlds=float(np.mean([len(r["worlds"]) for r in records])),
            mean_seconds=float(np.mean([r["seconds"] for r in records])),
            fallback=sum(r["fallback"] for r in records),
            correct=matches,
            resolved=total,
        )
    return result


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    mid.readiness()
    model = mid.load_live_rust_policy(mid.CHECKPOINT, device="cpu", auto_expand_dex=False)
    _, pool = mid.load_pools()
    rows = [r for seed in SEEDS for r in verify(seed, model, pool)]
    require(len({r["game_seed"] for r in rows}) == 768, "Duplicate games")
    result = summary(rows)
    save_json(OUT / "summary.json", result)
    for k, v in result.items():
        print(
            k,
            v["score"],
            v["changed"],
            v["difference"]["gain"],
            v["difference"]["ci95"],
            v["matched"]["n"],
            v["mean_worlds"],
            v["mean_seconds"],
        )


if __name__ == "__main__":
    main()
