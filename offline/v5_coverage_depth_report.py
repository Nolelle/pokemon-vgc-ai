"""Aggregate the fixed phase-balanced public-prefix depth sample."""

from __future__ import annotations

from collections import Counter, defaultdict
import json

import numpy as np

from offline.v5_coverage_depth_replay import OUT, plan


def labels(row):
    if "coverage" in row:
        worlds = [w for w in row["coverage"] if w["used_in_search"]]
        legal, selected = "legal_variants", "searched_variants"
    else:
        worlds = [w for w in row["fast_coverage"] if w["used"]]
        legal, selected = "legal", "selected"
    weight = sum(w["weight"] for w in worlds)
    for slot, kind in ((0, row["components"][0]["kind"]), (1, row["components"][1]["kind"]), (None, "joint")):
        matches = [w["joint"] if slot is None else w["slots"][slot] for w in worlds]
        if not matches or any(m is None for m in matches):
            continue
        result = {"kind": kind, "tag": row["battle_tag"],
                  "any_legal": any(m[legal] > 0 for m in matches),
                  "any_selected": any(m[selected] > 0 for m in matches),
                  "mass_legal": sum(w["weight"] for w, m in zip(worlds, matches) if m[legal] > 0)/weight,
                  "mass_selected": sum(w["weight"] for w, m in zip(worlds, matches) if m[selected] > 0)/weight}
        yield result


def coverage(rows):
    categories = defaultdict(list)
    for row in rows:
        for label in labels(row):
            categories[label["kind"]].append(label)
    return {
        kind: {"n": len(rs), "any_legal": sum(r["any_legal"] for r in rs),
               "any_selected": sum(r["any_selected"] for r in rs),
               "mean_mass_legal": float(np.mean([r["mass_legal"] for r in rs])),
               "mean_mass_selected": float(np.mean([r["mass_selected"] for r in rs])),
               "legal_but_not_selected": sum(r["any_legal"] and not r["any_selected"] for r in rs)}
        for kind, rs in categories.items()
    }


def joint_difference(rows):
    """Cluster by battle, retaining its changed and unchanged decisions together."""
    games = defaultdict(lambda: np.zeros((2, 3)))
    for row in rows:
        for label in labels(row):
            if label["kind"] == "joint":
                games[row["battle_tag"]][int(row["changed"])] += [
                    label["any_selected"], label["mass_selected"], 1,
                ]
    cells = np.stack(list(games.values()))
    totals = cells.sum(axis=0)
    point = totals[:, :2] / totals[:, 2, None]
    rng = np.random.default_rng(20261220)
    counts = rng.multinomial(len(cells), np.full(len(cells), 1 / len(cells)), size=20000)
    boot = (counts @ cells.reshape(len(cells), 6)).reshape(-1, 2, 3)
    valid = boot[(boot[:, :, 2] > 0).all(axis=1)]
    rates = valid[:, :, :2] / valid[:, :, 2, None]
    return {name: {"difference": float((point[1] - point[0])[i]),
                   "cluster_ci95": np.quantile(rates[:, 1, i] - rates[:, 0, i], [.025, .975]).tolist()}
            for i, name in enumerate(("any_selected", "mass_selected"))}


def weighted(rows, field, summarize):
    weights = np.array([r["weight"] for r in rows])
    return float(np.average([summarize(r[field]) for r in rows], weights=weights) / 2)


def paired_estimates(rows):
    records = []
    for row in rows:
        record = {"tag": row["battle_tag"], "phase": row["phase"], "turn": row["turn"],
                  "won": row["won"], "shallow_draw_match": row["shallow_draw_match"],
                  "depth_draw_match": row["depth_draw_match"]}
        comparison = row["comparisons"]
        if comparison:
            for field in ("shallow_advantage", "blended_advantage"):
                record[field] = weighted(comparison, field, float)
        observed = row["observed_replay"]
        if observed:
            for field in ("shallow_delta", "deep_delta"):
                for label, function in (("min", min), ("mean", np.mean), ("max", max)):
                    record[field + "_" + label] = weighted(observed, field, function)
            record["observed_world_weight"] = sum(w["weight"] for w in observed)
            record["any_actual_omission"] = any(w["omitted"] for w in observed)
        records.append(record)
    return records


def aggregate(records):
    result = {}
    for field in ("shallow_advantage", "blended_advantage",
                  "shallow_delta_min", "shallow_delta_mean", "shallow_delta_max",
                  "deep_delta_min", "deep_delta_mean", "deep_delta_max"):
        subset = [r for r in records if field in r]
        if not subset:
            continue
        groups = defaultdict(list)
        for row in subset:
            groups[row["tag"]].append(row[field])
        totals = np.array([(sum(rs), len(rs)) for rs in groups.values()])
        rng = np.random.default_rng(20261220)
        counts = rng.multinomial(len(groups), np.full(len(groups), 1 / len(groups)), size=20000)
        boot = counts @ totals
        draws = boot[:, 0] / boot[:, 1]
        values = np.array([r[field] for r in subset])
        result[field] = {"n": len(subset), "games": len(groups),
                         "mean": float(np.mean(values)), "ci95": np.quantile(draws, [.025, .975]).tolist(),
                         "positive": int((values > 0).sum()), "negative": int((values < 0).sum()),
                         "ties": int((values == 0).sum())}
    return result


def main():
    rows = [r for shard in (0, 1) for r in map(json.loads, (OUT / f"replay_{shard}.jsonl").read_text().splitlines())]
    def key(r):
        return r["battle_tag"], r["decision_sequence"]
    if len(rows) != len(plan()) or {key(r) for r in rows} != {key(r) for r in plan()}:
        raise ValueError("sample incomplete or duplicate")
    ok = [r for r in rows if r["status"] == "ok"]
    changed = [r for r in ok if r["changed"]]
    unchanged = [r for r in ok if not r["changed"]]
    estimates = paired_estimates(changed)
    matched = [r for r in estimates if r["shallow_draw_match"] and r["depth_draw_match"]]
    result = {
        "status": dict(Counter(r["status"] for r in rows)),
        "exclusions": dict(Counter(r["reason"] for r in rows if r["status"] != "ok")),
        "belief_hash_matches": sum(r["belief_hash_match"] for r in ok),
        "changed_coverage": coverage(changed), "unchanged_coverage": coverage(unchanged),
        "changed_phase_coverage": {phase: coverage([r for r in changed if r["phase"] == phase])
                                  for phase in ("turn1", "turn2-5", "turn6+")},
        "reproduction": {field: sum(r[field] for r in changed) for field in (
            "shallow_actions_match", "depth_actions_match", "shallow_draw_match", "depth_draw_match")},
        "both_draws_match": len(matched), "changed_full_n": len(changed),
        "estimates": aggregate(estimates), "matching_draw_estimates": aggregate(matched),
        "estimate_by_phase": {phase: aggregate([r for r in matched if r["phase"] == phase])
                              for phase in ("turn1", "turn2-5", "turn6+")},
        "observed_replay_coverage": {"n": sum("observed_world_weight" in r for r in estimates),
                                     "any_omitted": sum(r.get("any_actual_omission", False) for r in estimates)},
        "position_estimates": estimates,
    }
    if all((OUT / f"coverage_{i}.jsonl").exists() for i in (0, 1)):
        full = [r for i in (0, 1) for r in map(json.loads, (OUT / f"coverage_{i}.jsonl").read_text().splitlines())]
        expected = {key(r) for r in json.loads((OUT / "census.json").read_text()) if r["normal_eligible"]}
        if len(full) == len(expected) and {key(r) for r in full} == expected:
            full_ok = [r for r in full if r["status"] == "ok"]
            fast_by_key = {key(r): r for r in full_ok}
            parity = [list(labels(r)) == list(labels(fast_by_key[key(r)])) for r in changed
                      if key(r) in fast_by_key]
            result["complete_coverage"] = {
                "n": len(full), "statuses": dict(Counter(r["status"] for r in full)),
                "exclusions": dict(Counter(r["reason"] for r in full if r["status"] != "ok")),
                "belief_hash_matches": sum(r["belief_hash_match"] for r in full_ok),
                "sample_full_fast_equal": sum(parity), "sample_full_fast_compared": len(parity),
                "changed": coverage([r for r in full_ok if r["changed"]]),
                "unchanged": coverage([r for r in full_ok if not r["changed"]]),
                "joint_difference": joint_difference(full_ok),
                "phases": {phase: {str(c): coverage([r for r in full_ok if r["phase"] == phase and r["changed"] is c])
                                   for c in (True, False)} for phase in ("turn1", "turn2-5", "turn6+")},
            }
    (OUT / "replay_summary.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps({k: v for k, v in result.items() if k != "position_estimates"}, indent=2))


if __name__ == "__main__":
    main()
