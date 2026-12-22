"""Evaluate actual submitted search columns with public execution labels, after play."""

import csv
import json
from collections import Counter, defaultdict
from unittest.mock import patch
import numpy as np
from ladder.v5_coverage_blocks import ROOT, CONTROL, N, campaign, runner
from offline import v5_ablation_rated as prior, v5_search_ratings as ratings
from offline.v5_coverage_screen import count, study


def game_counts(game):
    state = json.loads(open(game["state_replay_path"]).read())
    traces = json.loads(open(game["trace_path"]).read())
    messages = state["messages"]
    if not any(m[:2] == ["", "rated"] for m in messages):
        raise ValueError("Missing rated marker")
    winners = [m[2] for m in messages if m[:2] == ["", "win"]]
    if game["won"] is not None and (
        len(winners) != 1 or (winners[0].lower() == state["player_username"].lower()) != game["won"]
    ):
        raise ValueError("Winner differs")
    records, markers, audit, _ = study.audit.protocol_evidence(state)
    totals = Counter()
    seen = set()
    for d, t in reversed(list(zip(state["decisions"], traces, strict=True))):
        if d["phase"] != "move" or d["turn"] in seen:
            continue
        seen.add(d["turn"])
        totals["moves"] += 1
        if study.audit.live_trace(traces, d)["status"] != "matched":
            raise ValueError("Trace alignment failed")
        rec = records.get(markers.get(d["observation_cutoff"]))
        note = t["notes"].get("rust_decision", {})
        worlds = note.get("reply_audit", {}).get("opponent_replies", [])
        if rec is None or rec["turn"] != d["turn"] or not worlds:
            totals["missing"] += 1
            continue
        labels = study.audit.observed_components(rec, audit)
        current = count(labels, [w["selected"] for w in worlds], d["turn"])
        baseline = count(labels, [w["baseline"] for w in worlds], d["turn"])
        totals.update(current)
        totals.update({"shadow_" + k: v for k, v in baseline.items() if k.endswith("_hit")})
        totals["added"] += current["joint_hit"] > baseline["joint_hit"]
        totals["lost"] += current["joint_hit"] < baseline["joint_hit"]
    return totals


def compare(rows, challenger):
    cycles = []
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: np.zeros(4))
    for i in range(0, len(rows), 10):
        cycle = rows[i : i + 10]
        means = []
        for j, arm in enumerate((CONTROL, challenger)):
            block = [r for r in cycle if r["arm"] == arm]
            if len(block) != 5:
                raise ValueError("Unbalanced cycle")
            means.append(np.mean([r["points"] for r in block]))
            for r in block:
                counts[r["opponent"]][2 * j : 2 * j + 2] += [r["points"], 1]
                groups[r["opponent"], r["roster"]][arm].append(r["points"])
        cycles.append(means[1] - means[0])
    rng = np.random.default_rng(20261220)
    draws = rng.choice(cycles, size=(50000, len(cycles))).mean(axis=1)
    mat = np.stack(list(counts.values()))
    w, n, v, m = mat[rng.integers(len(mat), size=(50000, len(mat)))].sum(axis=1).T
    valid = (m > 0) & (n > 0)
    common = [g for g in groups.values() if len(g) == 2]
    weights = [min(map(len, g.values())) for g in common]
    return dict(
        gap=float(np.mean(cycles)),
        cycles=cycles,
        cycle95=np.quantile(draws, [0.025, 0.975]).tolist(),
        opponent95=np.quantile(v[valid] / m[valid] - w[valid] / n[valid], [0.025, 0.975]).tolist(),
        matched_groups=len(weights),
        overlap_weight=sum(weights),
        matched_gap=float(
            np.average(
                [np.mean(g[challenger]) - np.mean(g[CONTROL]) for g in common], weights=weights
            )
        )
        if weights
        else None,
    )


def main():
    records = runner.previous.read_log(ROOT / "ladder.jsonl")
    manifest = json.loads((ROOT / "manifest.json").read_text())
    challenger = manifest["arms"][1]
    with (
        campaign(challenger),
        patch.multiple(ratings, arm_at=runner.arm_at, ARMS=runner.ARMS, SCHEDULE=runner.SCHEDULE),
    ):
        if list(runner.SCHEDULE) != manifest["schedule"]:
            raise ValueError("Schedule drift")
        rows, stats = ratings.analyze(records)
    # The previous 200-game report assumes ABBA order and a "selective" arm.
    # Keep only individual game ratings; use this experiment's ten-game cycles.
    for key in ("cycle_differences", "selective_minus_original", "approx_ci95"):
        stats.pop(key, None)
    totals = defaultdict(Counter)
    for row, game in zip(rows, records, strict=True):
        arm = row["arm"]
        if game["rust_search_settings"]["ablation"] != arm:
            raise ValueError("Wrong arm")
        roster, actions = prior.inspect_record(game)
        c = game_counts(game)
        totals[arm].update(c)
        totals[arm].update(actions)
        row.update(
            opponent=game["opponent"].lower(),
            roster=roster,
            joint=c["joint"],
            hits=c["joint_hit"],
            baseline=c["shadow_joint_hit"],
        )
    stats.update(
        coverage=totals,
        opponents=len({r["opponent"] for r in rows}),
        rosters=len({r["roster"] for r in rows}),
    )
    if len(rows) == N * 2:
        stats["comparison"] = compare(rows, challenger)
    with (ROOT / "ratings.csv").open("w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
