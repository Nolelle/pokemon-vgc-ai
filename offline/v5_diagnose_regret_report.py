"""Summarize full override census and independent paired terminal estimates."""

from __future__ import annotations

from collections import Counter, defaultdict
import json

import numpy as np

from offline import audit_ladder_decisions as audit
from offline.v5_diagnose_regret import ARMS, LOG, OUT, games
from offline.v5_diagnose_regret_terminal import PHASES, REPEATS, census_rows, sample
from vgc.damage import to_id


def census_report(rows):
    result = {}
    for arm in ARMS:
        subset = [r for r in rows if r["arm"] == arm]
        result[arm] = {}
        for phase in ("all", *PHASES, "forced_switch"):
            rs = [r for r in subset if phase == "all" or r["phase_bin"] == phase]
            result[arm][phase] = {"n": len(rs), "mapped_overrides": sum(r["mapped_override"] for r in rs),
                                  "trace_overrides": sum(r["trace_override"] for r in rs),
                                  "wire_overrides": sum(r["wire_override"] for r in rs),
                                  "joint_known_overrides": sum(r["mapped_override"] and r["joint_known"] for r in rs),
                                  "exact_agreement": sum(r["mapped_override"] == r["trace_override"] == r["wire_override"]
                                                         for r in rs)}
    return result


def metrics(rows, opponents):
    if not rows:
        return None
    points = np.array([r["points"] for r in rows])
    if points.shape != (len(rows), REPEATS, 2) or not np.isin(points, [0, .5, 1]).all():
        raise ValueError("invalid terminal outcome array")
    individual = points.mean(axis=1)
    delta = individual[:, 1] - individual[:, 0]
    by_opponent = defaultdict(list)
    for r, d in zip(rows, delta, strict=True):
        by_opponent[opponents[r["battle_tag"]]].append(d)
    rng = np.random.default_rng(49260206)
    totals = np.asarray([(sum(ds), len(ds)) for ds in by_opponent.values()])
    weights = rng.multinomial(len(totals), np.full(len(totals), 1/len(totals)), size=20000)
    totals = weights @ totals
    draws = totals[:, 0] / totals[:, 1]
    point_delta = points[:, :, 1] - points[:, :, 0]
    return {"positions": len(rows), "opponents": len(by_opponent), "pairs": len(rows)*REPEATS,
            "branches": 2 * len(rows)*REPEATS, "raw_score": float(points[:, :, 0].mean()),
            "search_score": float(points[:, :, 1].mean()), "gain": float(delta.mean()),
            "cluster_ci95": np.quantile(draws, [.025,.975]).tolist(),
            "positions_helped": int((delta > 0).sum()), "positions_hurt": int((delta < 0).sum()),
            "positions_tied": int((delta == 0).sum()),
            "paired_draws_helped": int((point_delta > 0).sum()), "paired_draws_hurt": int((point_delta < 0).sum()),
            "paired_draws_tied": int((point_delta == 0).sum()),
            "mean_compatible_mass": float(np.mean([r["compatible_mass"] for r in rows])),
            "reply_covered": sum(r["actual_observed_reply_in_columns"] for r in rows)}


def phase_weighted(rows, opponent, counts):
    cells = defaultdict(lambda: np.zeros((len(PHASES), 2)))
    for r in rows:
        phase = PHASES.index(r["phase_bin"])
        points = np.asarray(r["points"])
        delta = float((points[:, 1] - points[:, 0]).mean())
        cells[opponent[r["battle_tag"]]][phase] += [delta, 1]
    table = np.stack(list(cells.values()))
    totals = table.sum(axis=0)
    weights = np.asarray([counts[p] for p in PHASES], dtype=float)
    weights /= weights.sum()
    if any(totals[:, 1] == 0):
        return None
    point = float((totals[:, 0] / totals[:, 1]) @ weights)
    rng = np.random.default_rng(49260206)
    boot = rng.multinomial(len(table), np.full(len(table), 1/len(table)), size=20000)
    draws = (boot @ table.reshape(len(table), -1)).reshape(-1, len(PHASES), 2)
    draws = draws[(draws[:, :, 1] > 0).all(axis=1)]
    estimates = (draws[:, :, 0] / draws[:, :, 1]) @ weights
    return {"gain": point, "cluster_ci95": np.quantile(estimates, [.025,.975]).tolist(),
            "phase_population_weights": dict(zip(PHASES, weights.tolist(), strict=True)),
            "bootstrap_draws": len(estimates)}


def main():
    rows = census_rows()
    counts = census_report(rows)
    if any(v["all"]["exact_agreement"] != v["all"]["n"] for v in counts.values()):
        raise ValueError("census raw/live override mismatch")
    terminal = [r for i in (0, 1) for r in map(json.loads, (OUT / f"terminal_{i}.jsonl").read_text().splitlines())]
    keys = {(r["battle_tag"], r["decision_sequence"]) for r in terminal}
    if len(terminal) != len(keys) or keys != {(r["battle_tag"], r["decision_sequence"]) for r in sample()}:
        raise ValueError("sample missing or duplicate")
    usable = [r for r in terminal if r["status"] == "ok" and r["terminal_status"] == "ok"]
    opponents = {g["battle_tag"]: to_id(g["opponent"]) for g in games()}
    report = {"census": counts, "source_log_sha256": audit.checkpoint_sha256(LOG),
              "sample_size": len(terminal), "terminal_positions": len(usable),
              "sample_status": dict(Counter(r["status"] for r in terminal)),
              "terminal_status": dict(Counter(r.get("terminal_status", "error") for r in terminal)),
              "exclusions": dict(Counter(r.get("exclusion", r.get("reason")) for r in terminal if r not in usable)),
              "both_arms": metrics(usable, opponents), "arms": {},
              "position_estimates": []}
    for arm in ARMS:
        population = [r for r in usable if r["arm"] == arm]
        report["arms"][arm] = {"overall": metrics(population, opponents),
                               "phases": {p: metrics([r for r in population if r["phase_bin"] == p], opponents) for p in PHASES},
                               "phase_weighted": phase_weighted(population, opponents, {p: counts[arm][p]["joint_known_overrides"]
                                                                                      for p in PHASES}),
                               "reply_covered": metrics([r for r in population if r["actual_observed_reply_in_columns"]], opponents),
                               "reply_omitted": metrics([r for r in population if not r["actual_observed_reply_in_columns"]], opponents)}
    for r in usable:
        points = np.asarray(r["points"])
        report["position_estimates"].append({"battle_tag": r["battle_tag"], "decision_sequence": r["decision_sequence"],
            "arm": r["arm"], "phase": r["phase_bin"], "turn": r["turn"],
            "raw_score": float(points[:, 0].mean()), "search_score": float(points[:, 1].mean()),
            "gain": float((points[:, 1] - points[:, 0]).mean()),
            "raw_mapped": r["sample"]["raw_mapped"], "played_mapped": r["sample"]["played_mapped"],
            "opponent_reply": r["sample"]["components"], "compatible_mass": r["compatible_mass"],
            "observed_reply_covered": r["actual_observed_reply_in_columns"]})
    (OUT / "summary.json").write_text(json.dumps(report, indent=2) + "\n")
    print(json.dumps({k: v for k, v in report.items() if k != "position_estimates"}, indent=2))


if __name__ == "__main__":
    main()
