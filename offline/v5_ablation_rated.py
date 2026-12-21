"""Verify sampled decisions and estimate paired score differences on 15-game cycles."""

import csv
from collections import Counter, defaultdict
import json
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
from ladder import v5_ablation_blocks as blocks
from offline import v5_search_ratings as ratings
from offline.v5_transfer_audit import base_species
from vgc.rl.rust_search import select_search_action_index

ROOT = Path("runs/ladder-v5-ablation")


def inspect_record(game):
    state = json.loads(Path(game["state_replay_path"]).read_text())
    foe = "p1" if state["player_side"] == "p2" else "p2"
    roster = tuple(
        sorted(base_species(x[3]) for x in state["messages"] if x[:3] == ["", "poke", foe])
    )
    if len(roster) != 6:
        raise ValueError("Missing roster")
    counts = Counter()
    for trace in json.loads(Path(game["trace_path"]).read_text()):
        note = trace["notes"].get("rust_decision")
        if not note or note.get("mode") != "rust-search":
            continue

        def pick(probs, actions):
            rng = np.random.default_rng()
            rng.bit_generator.state = note["selection_state"]
            if len(actions) != len(probs) or not np.isclose(sum(probs), 1):
                raise ValueError("Invalid probability distribution")
            idx = select_search_action_index(SimpleNamespace(probabilities=probs), rng)
            return idx, actions[idx]

        idx, choice = pick(note["probabilities"], note["actions"])
        if idx != note["selected_index"]:
            raise ValueError("Selection replay failed")
        counts["verified"] += 1
        counts["remapped"] += choice != note["chosen_wire"]
        kind = trace["notes"]["clock"]["decision_kind"]
        if kind == "forced_switch":
            counts["forced"] += 1
        else:
            counts["regular"] += 1
            counts["rows"] += len(
                (note.get("selective_blend") or {}).get("shallow_actions", note["actions"])
            )
        blend = note.get("selective_blend")
        if blend and blend["applied"]:
            _, shallow = pick(blend["shallow_probabilities"], blend["shallow_actions"])
            counts["completed"] += 1
            counts["depth_changed_choice"] += shallow != choice
    return roster, counts


def contrast(rows, arm):
    groups = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: np.zeros(4))
    diffs = []
    for i in range(0, 270, 15):
        cycle = rows[i : i + 15]
        means = []
        for j, mode in enumerate(("original", arm)):
            matched = [r for r in cycle if r["arm"] == mode]
            assert len(matched) == 5
            means.append(np.mean([r["points"] for r in matched]))
            for r in matched:
                groups[r["opponent"], r["roster"]][mode].append(r["points"])
                counts[r["opponent"]][2 * j : 2 * j + 2] += [r["points"], 1]
        diffs.append(means[1] - means[0])
    rng = np.random.default_rng(20261220)
    draws = rng.choice(diffs, size=(50000, len(diffs))).mean(1)
    mat = np.stack(list(counts.values()))
    w, n, v, m = mat[rng.integers(len(mat), size=(50000, len(mat)))].sum(1).T
    valid = (m > 0) & (n > 0)
    opponents = v[valid] / m[valid] - w[valid] / n[valid]
    common = [g for g in groups.values() if len(g) == 2]
    weights = [min(map(len, g.values())) for g in common]
    return dict(
        gap=float(np.mean(diffs)),
        cycles=diffs,
        cycle_interval=np.quantile(draws, [0.0125, 0.9875]).tolist(),
        opponent_interval=np.quantile(opponents, [0.0125, 0.9875]).tolist(),
        overlap_groups=len(common),
        matched_games_per_arm=sum(weights),
        matched_gap=float(
            np.average([np.mean(g[arm]) - np.mean(g["original"]) for g in common], weights=weights)
        )
        if common
        else None,
    )


def main():
    records = blocks.previous.read_log(ROOT / "ladder.jsonl")
    with patch.multiple(ratings, arm_at=blocks.arm_at, ARMS=blocks.ARMS, SCHEDULE=blocks.SCHEDULE):
        rows, stats = ratings.analyze(records)
    counters = {m: Counter() for m in blocks.ARMS}
    for row, game in zip(rows, records, strict=True):
        arm = row["arm"]
        if game["rust_search_settings"]["ablation"] != arm:
            raise ValueError("Schedule changed")
        roster, counts = inspect_record(game)
        row.update(roster=roster, opponent=game["opponent"].lower())
        counters[arm].update(counts)
    stats.update(
        actions=counters,
        opponents=len({r["opponent"] for r in rows}),
        rosters=len({r["roster"] for r in rows}),
    )
    if len(rows) == 270:
        stats["contrasts"] = {arm: contrast(rows, arm) for arm in ("width", "depth")}
    with (ROOT / "ratings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    (ROOT / "ratings.json").write_text(json.dumps(stats, indent=2) + "\n")
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
