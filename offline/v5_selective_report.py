"""Verify and summarize the selective-depth screen with paired terminal outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from offline.v52_audit import interval
from offline.v5_selective import ARMS, screen_roots
from selfplay.v5_teacher import digest, load_pools, save_json
from vgc.rl.rust_search import select_search_action_index


def verify(folder):
    _, pool = load_pools()
    expected, _ = screen_roots(pool)
    inputs = {r["game_seed"]: r for r in expected}
    rows = []
    total = 0
    for shard in range(2):
        d = folder / str(shard)
        data = json.loads((d / "results.json").read_text())
        before = json.loads((d / "roots.json").read_text())
        plan = json.loads((d / "plan.json").read_text())
        if plan != before["plan"] or plan != data["plan"] or plan["shard"] != shard:
            raise ValueError("Plan drift")
        if len(data["rows"]) != len(before["rows"]) or plan["shards"] != 2 or plan["repeats"] != 24:
            raise ValueError("Incomplete shard")
        for path, expected_digest in plan["sources"].items():
            if digest(path) != expected_digest:
                raise ValueError(f"Source changed: {path}")
        rng = np.random.default_rng(plan["terminal_seed"])
        want_seeds = rng.integers(1, 65536, (len(data["rows"]), plan["repeats"], 4)).tolist()
        want_draws = rng.integers(0, 2**63, (len(data["rows"]), plan["repeats"])).tolist()
        branches = 0
        for i, (row, old) in enumerate(zip(data["rows"], before["rows"], strict=True)):
            if any(row[k] != v for k, v in old.items()):
                raise ValueError("Choices changed after rollout")
            source = inputs.pop(row["game_seed"])
            if source["obs_sha256"] != row["obs_sha256"] or source["roster"] != row["roster"]:
                raise ValueError("Wrong root")
            if row["seeds"] != want_seeds[i] or row["draws"] != want_draws[i]:
                raise ValueError("Continuation seed drift")
            candidates = row["candidates"]
            points = np.asarray(row["terminal"])
            if (
                points.shape != (plan["repeats"], len(candidates))
                or not np.isin(points, [0, 0.5, 1]).all()
            ):
                raise ValueError("Incomplete terminal outcomes")
            if len(set(candidates)) != len(candidates):
                raise ValueError("Duplicate continuation branch")
            baseline = source["searches"]["10x4"]
            ref = row["choices"]["reference"]
            if (
                ref["choice"] != baseline["choice"]
                or ref["actions"] != baseline["candidate_actions"]
                or ref["probabilities"] != baseline["candidate_probs"]
                or ref["worlds"] != baseline["worlds"]
            ):
                raise ValueError("Reference replay mismatch")
            for arm in ARMS:
                r = row["choices"][arm]
                if arm != "reference" and r["actions"] != row["detail"]["shortlist"]:
                    raise ValueError("Shortlist changed between arms")
                rng = np.random.default_rng(row["search_seed"])
                rng.integers(0, 2**31)
                mapped = r["mapped"]
                probs = list(mapped.values())
                pick = list(mapped)[
                    select_search_action_index(SimpleNamespace(probabilities=probs), rng)
                ]
                if not np.isclose(sum(probs), 1) or pick != r["choice"] or pick not in candidates:
                    raise ValueError("Choice replay drift")
                if not 0 < r["elapsed_seconds"] < 1000:
                    raise ValueError("Invalid timing")
            branches += points.size
            rows.append(row)
        if branches != data["branches"]:
            raise ValueError("Branch count drift")
        total += branches
    if inputs or len(rows) != 96:
        raise ValueError("Missing source positions")
    return rows, total


def summarize(rows):
    groups = [tuple(r["roster"]) for r in rows]
    references = [r["choices"]["reference"]["choice"] for r in rows]
    outcomes = [
        dict(zip(r["candidates"], np.asarray(r["terminal"]).mean(0), strict=True)) for r in rows
    ]
    ref = np.array([y[a] for a, y in zip(references, outcomes, strict=True)])
    result = {}
    for arm in ARMS:
        decisions = [r["choices"][arm]["choice"] for r in rows]
        times = np.array([r["choices"][arm]["elapsed_seconds"] for r in rows])
        actual = np.array([y[a] for a, y in zip(decisions, outcomes, strict=True)])
        result[arm] = dict(
            score=float(actual.mean()),
            changed=sum(a != b for a, b in zip(decisions, references, strict=True)),
            paired=interval(actual - ref, groups),
            timing=dict(
                mean=float(times.mean()),
                median=float(np.median(times)),
                p95=float(np.quantile(times, 0.95)),
                maximum=float(times.max()),
                over10=int((times > 10).sum()),
            ),
            deadline={},
        )
        for seconds in (5, 10, 15):
            # With no raw-policy branch, compare to the completed reference. Only changes
            # from the deeper arm that finishes within this budget count as progress.
            use = times <= seconds
            realized = np.where(use, actual, ref)
            result[arm]["deadline"][seconds] = dict(
                score=float(realized.mean()),
                changed=sum(
                    a != b and bool(u) for a, b, u in zip(decisions, references, use, strict=True)
                ),
                paired=interval(realized - ref, groups),
                completed=int(use.sum()),
            )
    return result


def run(folder):
    rows, branches = verify(folder)
    counts = Counter(r["realized_turn"] for r in rows)
    unique = {r["obs_sha256"] for r in rows}
    result = dict(
        roots=len(rows),
        distinct_observations=len(unique),
        terminal_branches=branches,
        turns=dict(counts),
        extra_rows_fraction=float(
            np.mean([r["detail"]["leaf_count"] / r["detail"]["full_leaf_count"] for r in rows])
        ),
        results=summarize(rows),
    )
    save_json(folder / "summary.json", result)
    for k, v in result["results"].items():
        print(k, v, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
