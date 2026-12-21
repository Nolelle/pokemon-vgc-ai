"""Frozen search comparison, independent of all development panels."""

import argparse
from contextlib import ExitStack
from functools import lru_cache
import json
from pathlib import Path
from time import perf_counter
from unittest.mock import patch

import numpy as np

from offline import v5_combined as combo, v5_adaptive as report, v5_scale as scale
from offline import v5_rerank as rank, v5_midgame_search as capture
from selfplay.v5_teacher import save_json, digest

OUT = Path("runs/v5_final_search")
SEEDS = tuple(range(91260000, 98260001, 1000000))
BASE = "10x4"
RANK = "10xrank"
ARMS = [BASE, "10xfull", "10xblend", RANK]
PATH = rank.OUT / "model.json"
original_check = report.check_record


@lru_cache(maxsize=1)
def frozen():
    data = json.loads(PATH.read_text())
    if data["primary"] != {"model": "nonlinear_pairwise", "gate": 0.0}:
        raise ValueError("Ranker changed")
    for path, expected in data["sources"].items():
        if digest(path) != expected:
            raise ValueError("Training source drift")
    model = data["models"]["nonlinear_pairwise"]
    return model, rank.loaded(model), capture.fit_forecasts(scale.mid.LADDER_SHA256)


def decide(game, side, policy, seed, raw, key, wide, force=False):
    if key not in (BASE, RANK):
        return combo.decide(game, side, policy, seed, raw, key, wide, force)
    if not hasattr(game, "_ranked"):
        model, net, fit = frozen()
        start = perf_counter()
        record = capture.run_search(game, side, policy, seed, raw)
        elapsed = perf_counter() - start
        if record["fallback"]:
            raise ValueError("Failed search mapping")
        actions = [a for a in record["mapped_actions"] if a is not None]
        row = dict(
            raw=raw,
            searches={"incumbent": record},
            realized_turn=int(game.battle.turn),
            predictions=capture.forecast(game, side, policy, fit),
            candidates=actions,
        )
        wires, x, context = rank.public_inputs(row)
        public = dict(actions=wires, x=x, context=context, incumbent=record["choice"], raw=raw)
        scores = rank.predict(public, model, net)
        selected = rank.decision(public, scores, 0)
        mapped = {}
        for a, p in zip(record["mapped_actions"], record["probabilities"], strict=True):
            if p > 0:
                if a is None:
                    raise ValueError("Unmapped solver action")
                mapped[a] = mapped.get(a, 0) + p
        base = dict(
            choice=record["choice"],
            confidence=max(mapped.values()),
            fallback=False,
            worlds=len(record["worlds"]),
            mapped=mapped,
            candidate_actions=record["actions"],
            candidate_probs=record["probabilities"],
            value=record["value"],
            elapsed_seconds=elapsed,
        )
        ranked = dict(
            choice=selected,
            worlds=base["worlds"],
            actions=wires,
            scores=scores.tolist(),
            elapsed_seconds=perf_counter() - start,
        )
        game._ranked = {BASE: base, RANK: ranked}
    if force:
        ref = combo.original(game, side, policy, seed, raw, BASE, wide)
        if scale.untimed(ref) != scale.untimed(game._ranked[BASE]):
            raise ValueError("Incumbent mismatch")
    return game._ranked[key]


def check(row, key):
    if key != RANK:
        original_check(row, key)
        return
    r = row["searches"][key]
    base = row["searches"][BASE]
    selected = rank.decision(
        dict(actions=r["actions"], incumbent=base["choice"], raw=row["raw"]),
        np.asarray(r["scores"]),
        0,
    )
    if (
        not np.isfinite(r["scores"]).all()
        or selected != r["choice"]
        or selected not in row["candidates"]
        or selected not in base["mapped"]
        or r["elapsed_seconds"] < base["elapsed_seconds"]
    ):
        raise ValueError("Ranked choice drift")


def analyze(rows):
    from offline.v5_combined_report import with_early_rule
    from statistics import NormalDist

    out = {}
    for t in (10, 11.6, 999):
        results = combo.score(rows, ARMS, t)
        results["early"] = report.evaluate(with_early_rule(rows), [BASE, "early"], t)["early"]
        for v in results.values():
            d = v["diff"]
            half = (d["ci95"][1] - d["gain"]) * NormalDist().inv_cdf(1 - 0.05 / 8) / 1.96
            v["adjusted"] = [d["gain"] - half, d["gain"] + half]
        out[str(t)] = results
    return out


def verify():
    panels = {}
    rows = []
    for seed in SEEDS:
        panel, arms = report.load(str(seed))
        if arms != ARMS or len(panel) != 192:
            raise ValueError("Incomplete schedule")
        panels[seed] = analyze(panel)
        rows += panel
        print("Verified", seed, flush=True)
    previous = set()
    seen = set()
    for directory in [
        combo.OUT,
        rank.TRAIN,
        rank.PROBE,
        Path("runs/v5_scale"),
        Path("runs/v5_width"),
    ]:
        for path in directory.rglob("roots.json"):
            for r in json.loads(path.read_text())["rows"]:
                previous.add(r["game_seed"])
                seen.add(r["obs_sha256"])
    novel = []
    for r in rows:
        if r["game_seed"] in previous:
            raise ValueError("Repeated source seed")
        previous.add(r["game_seed"])
        if r["obs_sha256"] not in seen:
            novel.append(r)
        seen.add(r["obs_sha256"])
    results = analyze(rows)
    results.update(
        panels=panels,
        novel=analyze(novel),
        n=len(rows),
        novel_n=len(novel),
        branches=sum(len(r["terminal"]) * len(r["candidates"]) for r in rows),
    )
    results["qualified"] = [
        k
        for k, v in results["10"].items()
        if v["diff"]["gain"] >= 0.005
        and v["adjusted"][0] > 0
        and results["999"][k]["diff"]["gain"] > 0
    ]
    save_json(OUT / "summary.json", results)
    for k, v in results["10"].items():
        print(k, v["score"], v["diff"]["gain"], v["adjusted"], v["changed"], v["p95"])
    print("Qualified", results["qualified"])


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--seed", type=int, default=91000000)
    p.add_argument("--verify", action="store_true")
    a = p.parse_args()
    sources = scale.SOURCES + [
        Path(__file__),
        PATH,
        *[Path(module.__file__) for module in (report, rank, capture, combo, combo.sel)],
        capture.FORECAST_SOURCE,
    ]
    with ExitStack() as stack:
        for m in (scale, report):
            for attr, value in (("decide", decide), ("SOURCES", sources), ("OUT", OUT)):
                stack.enter_context(patch.object(m, attr, value))
        stack.enter_context(patch.object(report, "check_record", check))
        if a.verify:
            verify()
        else:
            scale.run(a.seed, a.shard, 4, 48 if a.seed in SEEDS else 1, ARMS, str(a.seed), 48)


if __name__ == "__main__":
    main()
