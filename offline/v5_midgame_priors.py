"""Scoring-only switch calibration control on the already frozen midgame matrices."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from offline.v52_audit import interval
from offline.v5_switch_study import EPS
from selfplay.v5_teacher import digest, save_json
from vgc.rl.replica_search import SampledWorld, search_sampled_worlds
from vgc.rl.rust_search import select_search_action_index


MODES = ("frozen_marginal_prior", "public_marginal_prior")


def adjusted_prior(world, forecasts, kind):
    """One deterministic categorical likelihood correction per supported public slot."""
    weights = np.asarray(world["priors"], dtype=float)
    p = weights / weights.sum()
    multiplier = np.ones(len(p))
    signatures = world["signatures"]
    if not all(w in signatures for w in world["columns"]):
        return weights.tolist()
    for slot, entry in forecasts.items():
        labels = [signatures[w][int(slot)][0] for w in world["columns"]]
        switch = np.asarray([v == "switch" for v in labels])
        move = np.asarray([v == "move" for v in labels])
        switch_mass = float(p[switch].sum())
        move_mass = float(p[move].sum())
        if switch_mass <= 0 or move_mass <= 0:
            continue
        current = switch_mass / (switch_mass + move_mass)
        target = float(np.clip(entry[kind], EPS, 1 - EPS))
        multiplier[switch] *= target / current
        multiplier[move] *= (1 - target) / (1 - current)
    if np.all(multiplier == 1):
        return weights.tolist()
    adjusted = p * multiplier
    return (adjusted / adjusted.sum()).tolist()


def solve_saved(root, mode):
    record = root["searches"]["incumbent"]
    worlds = record["worlds"]
    rows = record["actions"]
    priors = [
        w["priors"]
        if mode == "incumbent"
        else adjusted_prior(w, root["predictions"]["slots"], mode.split("_")[0])
        for w in worlds
    ]
    sample = [SampledWorld(i, i, w["weight"]) for i, w in enumerate(worlds)]
    result = search_sampled_worlds(
        -1,
        sample,
        lambda obs: rows if obs == -1 else worlds[obs]["columns"],
        lambda i, _a, _b: np.asarray(worlds[i]["matrix"]),
        action_key=str,
        max_actions=8,
        max_worlds=4,
        iterations=2000,
        worst_case_weight=record["worst_case_weight"],
        opponent_priors=lambda i, _columns: priors[i],
    )
    mapping = {}
    fallback = False
    for wire, p in zip(record["mapped_actions"], result.probabilities, strict=True):
        if p <= 0:
            continue
        if wire is None:
            fallback = True
            break
        mapping[wire] = mapping.get(wire, 0.0) + float(p)
    rng = np.random.default_rng(root["search_seed"])
    rng.integers(0, 2**31)
    choice = (
        root["raw"]
        if fallback
        else list(mapping)[
            select_search_action_index(SimpleNamespace(probabilities=list(mapping.values())), rng)
        ]
    )
    return dict(
        choice=choice,
        probabilities=list(result.probabilities),
        value=float(np.clip(result.value, -1, 1)),
        priors=priors,
        fallback=fallback,
        worlds_changed=sum(a != b["priors"] for a, b in zip(priors, worlds, strict=True)),
    )


def choose(folder):
    plan = json.loads((folder / "prior_intervention_plan.json").read_text())
    if (
        plan["roots_sha256"] != digest(folder / "roots.json")
        or plan["terminal_file_exists_at_declaration"]
    ):
        raise ValueError("Pre-terminal intervention plan drift")
    roots = json.loads((folder / "roots.json").read_text())["rows"]
    records = []
    for i, root in enumerate(roots):
        baseline = solve_saved(root, "incumbent")
        original = root["searches"]["incumbent"]
        if baseline["choice"] != original["choice"] or baseline["value"] != original["value"]:
            raise ValueError("Incumbent solution reconstruction drift")
        np.testing.assert_array_equal(baseline["probabilities"], original["probabilities"])
        records.append(dict(index=i, variants={mode: solve_saved(root, mode) for mode in MODES}))
        if (i + 1) % 48 == 0:
            print(f"frozen prior-control choices {i + 1}/{len(roots)}", flush=True)
    save_json(folder / "prior_choices.json", dict(plan=plan, rows=records))


def evaluate(folder):
    before = json.loads((folder / "prior_choices.json").read_text())
    outcome = json.loads((folder / "results.json").read_text())
    if before["plan"]["roots_sha256"] != digest(folder / "roots.json"):
        raise ValueError("Root evidence changed")
    rows = outcome["rows"]
    if len(rows) != len(before["rows"]):
        raise ValueError("Missing prior-control roots")
    raw = []
    incumbent = []
    scores = {mode: [] for mode in MODES}
    soft = {mode: [] for mode in MODES}
    groups = [tuple(r["roster"]) for r in rows]
    for i, (root, record) in enumerate(zip(rows, before["rows"], strict=True)):
        if record["index"] != i:
            raise ValueError("Misaligned prior-control root")
        points = np.asarray(root["terminal"]).mean(0)
        base = root["searches"]["incumbent"]
        raw.append(points[0])
        incumbent.append(points[root["candidates"].index(base["choice"])])
        for mode in MODES:
            variant = record["variants"][mode]
            scores[mode].append(points[root["candidates"].index(variant["choice"])])
            if variant["fallback"]:
                soft[mode].append(points[0])
            else:
                soft[mode].append(
                    sum(
                        q * points[root["candidates"].index(w)]
                        for w, q in zip(
                            base["mapped_actions"], variant["probabilities"], strict=True
                        )
                        if w is not None
                    )
                )
    raw = np.asarray(raw)
    incumbent = np.asarray(incumbent)
    summary = {}
    for mode in MODES:
        variants = [r["variants"][mode] for r in before["rows"]]
        summary[mode] = dict(
            score=float(np.mean(scores[mode])),
            gain_vs_raw=interval(np.asarray(scores[mode]) - raw, groups),
            gain_vs_incumbent=interval(np.asarray(scores[mode]) - incumbent, groups),
            soft_gain_vs_raw=interval(np.asarray(soft[mode]) - raw, groups),
            changed=sum(
                v["choice"] != row["searches"]["incumbent"]["choice"]
                for v, row in zip(variants, rows, strict=True)
            ),
            changed_worlds=sum(v["worlds_changed"] for v in variants),
            fallbacks=sum(v["fallback"] for v in variants),
        )
    summary["public_vs_frozen"] = interval(
        np.asarray(scores[MODES[1]]) - np.asarray(scores[MODES[0]]), groups
    )
    save_json(folder / "prior_summary.json", summary)
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--evaluate", action="store_true")
    args = parser.parse_args()
    if args.evaluate:
        evaluate(args.folder)
    else:
        choose(args.folder)
