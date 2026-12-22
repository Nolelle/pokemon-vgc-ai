"""Verify frozen public Monte Carlo choices and independent paired outcomes."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path

import numpy as np

from offline.v52_audit import interval
from offline.v5_public_mc import ARMS, allocate, roots, score_candidates
from selfplay.v5_teacher import digest, load_pools, save_json


def verify_rollout(row, source, plan):
    detail = row["detail"]
    choices = row["choices"]
    if (
        choices["reference"] != source["searches"]["10x4"]["choice"]
        or detail["baseline_actions"] != source["searches"]["10x4"]["candidate_actions"]
    ):
        raise ValueError("Original search changed")
    np.testing.assert_array_equal(
        detail["baseline_probs"], source["searches"]["10x4"]["candidate_probs"]
    )
    counts, weights = allocate(detail["weight"], plan["groups"])
    if counts != detail["counts"] or len(counts) != detail["worlds"]:
        raise ValueError("Hypothesis allocation changed")
    candidates = detail["candidates"]
    allowed = {
        source["raw"],
        *source["searches"]["10x4"]["mapped"],
        *source["searches"]["full8"]["mapped"],
    }
    if (
        candidates[0] != choices["reference"]
        or not set(candidates) <= allowed
        or len(set(candidates)) != len(candidates)
        or len(candidates) > 4
    ):
        raise ValueError("Candidate set changed")
    if any(
        set(m) != set(candidates) or len(set(m.values())) != len(candidates)
        for m in detail["mappings"]
    ):
        raise ValueError("Missing or duplicate hypothetical semantic maps")
    if not detail["finished"] or detail["reason"] == "single_common_action":
        if any(choices[a] != choices["reference"] for a in ARMS):
            raise ValueError("Incomplete paired rollout selected a challenger")
        return
    p = np.asarray(detail["points"])
    if p.shape != (plan["groups"], len(candidates)) or p.size != detail["branches"]:
        raise ValueError("Missing public terminal branches")
    streams = detail["streams"]
    rng = np.random.default_rng(detail["mc_seed"])
    expected_groups = [wi for wi, n in enumerate(counts) for _ in range(n)]
    seeds = rng.integers(1, 65536, (plan["groups"], 4)).tolist()
    draws = rng.integers(0, 2**63, plan["groups"]).tolist()
    if (
        streams["groups"] != expected_groups
        or streams["simulator_seeds"] != seeds
        or streams["action_seeds"] != draws
    ):
        raise ValueError("Public paired draw drift")
    if len(streams["opponent_replies"]) != plan["groups"]:
        raise ValueError("Missing root reply samples")
    derived = score_candidates(p, counts, weights)
    for k in ("scores", "gain", "se", "guarded"):
        np.testing.assert_allclose(derived[k], detail["score"][k], atol=1e-12)
    for a in ("mc_guarded", "mc_greedy"):
        if choices[a] != candidates[derived[a]] or derived[a] != detail["score"][a]:
            raise ValueError("Frozen MC action cannot be reproduced")


def verify(folder):
    _, pool = load_pools()
    expected, _ = roots(pool)
    source = {r["game_seed"]: r for r in expected}
    rows = []
    branches = 0
    for path in sorted(folder.glob("*/results.json")):
        data = json.loads(path.read_text())
        before = json.loads((path.parent / "roots.json").read_text())
        plan = json.loads((path.parent / "plan.json").read_text())
        if (
            plan != data["plan"]
            or plan != before["plan"]
            or plan["pilot"]
            or plan["arms"] != list(ARMS)
        ):
            raise ValueError("Screen plan drift")
        for name, expected_hash in plan["sources"].items():
            if digest(name) != expected_hash:
                raise ValueError(f"Screen source changed: {name}")
        if len(data["rows"]) != len(plan["schedule"]) or len(before["rows"]) != len(data["rows"]):
            raise ValueError("Incomplete screen rows")
        rng = np.random.default_rng(plan["terminal_seed"])
        seeds = rng.integers(1, 65536, (len(data["rows"]), plan["repeats"], 4)).tolist()
        draws = rng.integers(0, 2**63, (len(data["rows"]), plan["repeats"])).tolist()
        count = 0
        for i, (row, old) in enumerate(zip(data["rows"], before["rows"], strict=True)):
            if any(row[k] != v for k, v in old.items()) or row["game_seed"] != plan["schedule"][i]:
                raise ValueError("Decision changed after independent terminal rollout")
            src = source.pop(row["game_seed"])
            if row["obs_sha256"] != src["obs_sha256"] or row["roster"] != src["roster"]:
                raise ValueError("Wrong source observation")
            verify_rollout(row, src, plan)
            if row["seeds"] != seeds[i] or row["draws"] != draws[i]:
                raise ValueError("Independent terminal seed drift")
            p = np.asarray(row["terminal"])
            if (
                p.shape != (plan["repeats"], len(row["candidates"]))
                or not np.isin(p, [0, 0.5, 1]).all()
            ):
                raise ValueError("Incomplete independent outcomes")
            if row["candidates"] != list(dict.fromkeys(row["choices"][a] for a in ARMS)):
                raise ValueError("Independent own comparison changed")
            rows.append(row)
            count += p.size
        if count != data["branches"]:
            raise ValueError("Terminal branch count mismatch")
        branches += count
    if source or len(rows) != 192:
        raise ValueError("Missing screen rows")
    return rows, branches


def measure(rows):
    groups = [tuple(r["roster"]) for r in rows]
    outcomes = [
        dict(zip(r["candidates"], np.mean(r["terminal"], axis=0), strict=True)) for r in rows
    ]
    ref = [r["choices"]["reference"] for r in rows]
    a = np.asarray([o[c] for o, c in zip(outcomes, ref, strict=True)])
    result = {}
    for arm in ARMS:
        chosen = [r["choices"][arm] for r in rows]
        vals = np.asarray([o[c] for o, c in zip(outcomes, chosen, strict=True)])
        diff = vals - a
        result[arm] = dict(
            score=float(vals.mean()),
            changed=sum(c != b for c, b in zip(chosen, ref, strict=True)),
            paired=interval(diff, groups),
        )
        if arm != "reference":
            usable = [
                i for i, r in enumerate(rows) if r["detail"]["finished"] and chosen[i] != ref[i]
            ]
            pred = [
                rows[i]["detail"]["score"]["gain"][rows[i]["detail"]["candidates"].index(chosen[i])]
                for i in usable
            ]
            result[arm]["mean_predicted_gain_changed"] = float(np.mean(pred)) if pred else None
            result[arm]["mean_observed_gain_changed"] = (
                float(np.mean(diff[usable])) if usable else None
            )
    return result


def run(folder):
    rows, branches = verify(folder)
    times = np.array([r["detail"]["seconds"] for r in rows])
    base = np.array([r["detail"]["base_seconds"] for r in rows])

    def timing(t):
        return dict(
            mean=float(t.mean()),
            median=float(np.median(t)),
            p95=float(np.quantile(t, 0.95)),
            max=float(t.max()),
            over10=int((t > 10).sum()),
        )

    total_proposed = sum(r["detail"]["coverage"]["proposed"] for r in rows)
    common = sum(r["detail"]["coverage"]["common"] for r in rows)
    result = dict(
        roots=len(rows),
        distinct_obs=len({r["obs_sha256"] for r in rows}),
        independent_branches=branches,
        public_branches=sum(r["detail"]["branches"] for r in rows),
        finished=sum(r["detail"]["finished"] for r in rows),
        reasons=dict(Counter(r["detail"]["reason"] for r in rows)),
        timing=dict(reference=timing(base), mc=timing(times)),
        coverage=dict(
            proposed=total_proposed,
            common=common,
            shortlists=float(np.mean([len(r["detail"]["candidates"]) for r in rows])),
            rows_with_novel=sum(r["detail"]["coverage"]["novel_in_shortlist"] > 0 for r in rows),
            ranked_full8=sum(r["detail"]["coverage"]["full8_ranked"] for r in rows),
            total_full8=sum(r["detail"]["coverage"]["full8_total"] for r in rows),
        ),
        results=measure(rows),
    )
    save_json(folder / "summary.json", result)
    print(json.dumps(result, indent=2), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("folder", type=Path)
    run(p.parse_args().folder)
