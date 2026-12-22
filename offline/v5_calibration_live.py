"""Audit live rating results and paired raw/calibrated reply predictions."""

from __future__ import annotations

import argparse
import csv
from collections import Counter, defaultdict
import json
import math
from pathlib import Path

import numpy as np

from ladder import v5_calibration_blocks as blocks
from offline import audit_ladder_decisions as audit, v5_ablation_rated as prior
from offline import v5_search_ratings as ratings
from offline.v5_coverage_screen import count
from vgc.damage import to_id
from vgc.rl.rust_search import _base_species_id

NLL_FLOOR = 1e-12
BLOCK_SIZE = 5
CYCLE_SIZE = len(blocks.ARMS) * BLOCK_SIZE
ALPHA = 0.05 / (len(blocks.ARMS) - 1)


def signature_identity(signature):
    """Marginalize hidden target assignments while retaining slot and Mega identity."""
    kind = signature[0]
    if kind == "move":
        return kind, signature[1], bool(signature[3])
    if kind == "switch":
        return kind, _base_species_id(signature[1])
    if kind == "pass":
        return (kind,)
    if kind == "raw":
        return kind, signature[1]
    raise ValueError(f"Unsupported reply signature: {signature!r}")


def label_identity(label):
    kind = label["kind"]
    if kind == "move":
        return kind, label["id"], bool(label["mega"])
    if kind == "switch":
        return kind, _base_species_id(label["id"])
    if kind == "pass":
        return (kind,)
    raise ValueError("A joint prediction requires both observed components")


def paired_scores(components, worlds):
    """Score both mixtures on the identical selected columns and sampled worlds.

    Each list is already normalized within its world. Aggregate target variants
    to the public joint action identity before mixing the world probabilities.
    """
    if len(components) != 2 or any(c["kind"] == "unknown" for c in components):
        return None
    if not worlds:
        raise ValueError("Missing sampled reply worlds")
    label = tuple(label_identity(c) for c in components)
    weights = np.asarray([w["weight"] for w in worlds], dtype=float)
    if not np.isfinite(weights).all() or (weights < 0).any() or weights.sum() <= 0:
        raise ValueError("Invalid world weights")
    weights /= weights.sum()
    distributions = {key: defaultdict(float) for key in ("raw_prior", "applied_prior")}
    for world, weight in zip(worlds, weights, strict=True):
        selected = world["selected"]
        if not selected or any(len(sig) != 2 for sig in selected):
            raise ValueError("Invalid selected joint replies")
        identities = [tuple(signature_identity(piece) for piece in sig) for sig in selected]
        for key, output in distributions.items():
            distribution = np.asarray(world[key], dtype=float)
            if (distribution.shape != (len(selected),) or not np.isfinite(distribution).all()
                    or (distribution < 0).any() or not np.isclose(distribution.sum(), 1.0, atol=1e-8)):
                raise ValueError(f"Invalid normalized {key} aligned to selected replies")
            for ident, prob in zip(identities, distribution, strict=True):
                output[ident] += float(weight * prob)
    result = {}
    for key, distribution in distributions.items():
        if not np.isclose(sum(distribution.values()), 1.0):
            raise ValueError("Marginal joint reply probabilities must sum to one")
        name = key.removesuffix("_prior")
        p = distribution.get(label, 0.)
        result[name] = {
            "probability": p,
            "nll": -math.log(max(p, NLL_FLOOR)),
            # Multiclass Brier evaluates all distinct observed-compatible identities,
            # including the omitted label with probability zero when necessary.
            "brier": sum(v * v for v in distribution.values()) + 1.0 - 2.0 * p,
        }
    result["covered"] = label in distributions["raw_prior"]
    return result


def game_counts(game, arm):
    state = json.loads(Path(game["state_replay_path"]).read_text())
    traces = json.loads(Path(game["trace_path"]).read_text())
    if game["battle_tag"] != state["battle_tag"]:
        raise ValueError("State bundle identity mismatch")
    if not any(m[:2] == ["", "rated"] for m in state["messages"]):
        raise ValueError("Missing rated marker")
    winners = [m[2] for m in state["messages"] if m[:2] == ["", "win"]]
    if game["won"] is not None and (
        len(winners) != 1 or (to_id(winners[0]) == to_id(state["player_username"])) != game["won"]
    ):
        raise ValueError("Winner differs")
    records, markers, label_audit, _ = audit.protocol_evidence(state)
    totals = Counter()
    predictions = []
    elapsed = []
    seen = set()
    for decision, trace in reversed(list(zip(state["decisions"], traces, strict=True))):
        if audit.live_trace(traces, decision)["status"] != "matched":
            raise ValueError("Trace alignment failed")
        notes = trace["notes"]
        note = notes.get("rust_decision", {})
        if note.get("mode") == "rust-search":
            blocks.validate(note, arm)
        if decision["phase"] != "team_preview":
            totals["decisions"] += 1
            totals["fallbacks"] += bool(trace["fallback_used"])
            totals["budget_trimmed"] += bool(note.get("budget_trimmed"))
            totals["policy_overrides"] += note.get("search_overrode_policy") is True
            totals["policy_override_known"] += isinstance(note.get("search_overrode_policy"), bool)
            totals["rust_fallbacks"] += note.get("mode") == "rust-search-fallback"
            clock = notes.get("clock")
            if clock is None:
                if not trace["fallback_used"]:
                    raise ValueError("Missing live decision clock")
                totals["clock_missing_on_fallback"] += 1
            else:
                elapsed.append(float(clock["elapsed_ms"]))
                totals["clock_" + clock["fallback_reason"]] += 1
                totals["clock_unknown_budget"] += clock["budget_s"] is None
        if decision["phase"] != "move" or decision["turn"] in seen:
            continue
        seen.add(decision["turn"])
        totals["moves"] += 1
        rec = records.get(markers.get(decision["observation_cutoff"]))
        worlds = note.get("reply_audit", {}).get("opponent_replies", [])
        if rec is None or rec["turn"] != decision["turn"] or not worlds:
            totals["missing"] += 1
            continue
        labels = audit.observed_components(rec, label_audit)
        current = count(labels, [w["selected"] for w in worlds], decision["turn"])
        baseline = count(labels, [w["baseline"] for w in worlds], decision["turn"])
        totals.update(current)
        totals.update({"shadow_" + k: v for k, v in baseline.items() if k.endswith("_hit")})
        totals["added"] += current["joint_hit"] > baseline["joint_hit"]
        totals["lost"] += current["joint_hit"] < baseline["joint_hit"]
        score = paired_scores(labels, worlds)
        if score is not None:
            if score["covered"] != bool(current["joint_hit"]):
                raise ValueError("Joint marginal scores disagree with exact coverage labels")
            predictions.append(dict(score, tag=game["battle_tag"], turn=decision["turn"],
                                    opponent=to_id(game["opponent"])))
    return totals, predictions, elapsed


def prediction_summary(rows):
    if not rows:
        return {"positions": 0}
    output = {"positions": len(rows), "battles": len({r["tag"] for r in rows}),
              "covered": sum(r["covered"] for r in rows), "nll_floor": NLL_FLOOR}
    for metric in ("probability", "nll", "brier"):
        raw, applied = (np.array([r[key][metric] for r in rows]) for key in ("raw", "applied"))
        diff = applied - raw
        cells = defaultdict(lambda: [0.0, 0])
        for r, d in zip(rows, diff, strict=True):
            cells[r["tag"]][0] += d
            cells[r["tag"]][1] += 1
        mat = np.array(list(cells.values()))
        rng = np.random.default_rng(20261220)
        weights = rng.multinomial(len(mat), np.full(len(mat), 1/len(mat)), size=20000)
        totals = weights @ mat
        draws = totals[:, 0] / totals[:, 1]
        output[metric] = {
            "raw": float(raw.mean()), "applied": float(applied.mean()),
            "applied_minus_raw": float(diff.mean()), "battle_cluster_ci95": np.quantile(draws, [.025, .975]).tolist(),
        }
    return output


def compare(rows, challenger):
    """Compare balanced complete 20-game randomized cycles, then shared opponents."""
    cycles = []
    groups = defaultdict(lambda: defaultdict(list))
    common_opponents = defaultdict(lambda: defaultdict(list))
    counts = defaultdict(lambda: np.zeros(4))
    for i in range(0, len(rows) - CYCLE_SIZE + 1, CYCLE_SIZE):
        cycle = rows[i:i + CYCLE_SIZE]
        if Counter(r["arm"] for r in cycle) != {a: BLOCK_SIZE for a in blocks.ARMS}:
            raise ValueError("Unbalanced randomized cycle")
        means = []
        for j, arm in enumerate((blocks.CONTROL, challenger)):
            block = [r for r in cycle if r["arm"] == arm]
            means.append(np.mean([r["points"] for r in block]))
            for r in block:
                counts[r["opponent"]][2*j:2*j+2] += [r["points"], 1]
                groups[r["opponent"], r["roster"]][arm].append(r["points"])
                common_opponents[r["opponent"]][arm].append(r["points"])
        cycles.append(float(means[1]-means[0]))
    if not cycles:
        return None
    rng = np.random.default_rng(20261220)
    draws = rng.choice(cycles, size=(50000, len(cycles))).mean(axis=1)
    mat = np.stack(list(counts.values()))
    w, n, v, m = mat[rng.integers(len(mat), size=(50000, len(mat)))].sum(axis=1).T
    valid = (m > 0) & (n > 0)

    def overlap(mapping):
        shared = [g for g in mapping.values() if len(g) == 2]
        weights = [min(len(g[blocks.CONTROL]), len(g[challenger])) for g in shared]
        return {"groups": len(shared), "overlap_weight": sum(weights),
                "games_control": sum(len(g[blocks.CONTROL]) for g in shared),
                "games_challenger": sum(len(g[challenger]) for g in shared),
                "matched_gap": float(np.average(
                    [np.mean(g[challenger]) - np.mean(g[blocks.CONTROL]) for g in shared], weights=weights
                )) if weights else None}
    quantiles = [ALPHA / 2, 1 - ALPHA / 2]
    return {
        "gap": float(np.mean(cycles)), "cycles": cycles, "n_cycles": len(cycles),
        "interval_level": 1 - ALPHA,
        "cycle_interval": np.quantile(draws, quantiles).tolist(),
        "opponent_interval": np.quantile(v[valid]/m[valid] - w[valid]/n[valid], quantiles).tolist(),
        "common_opponents": overlap(common_opponents), "common_opponent_rosters": overlap(groups),
    }


def analyze(records, schedule):
    rows, totals, elapsed, predictions = [], defaultdict(Counter), defaultdict(list), defaultdict(list)
    last = None
    for i, game in enumerate(records):
        arm = schedule[i // BLOCK_SIZE]
        if game["rust_search_settings"]["ablation"] != arm:
            raise ValueError("Wrong arm assignment")
        before, after = ratings.rating(game)
        gap = before - last if before is not None and last is not None else None
        change = after - before if after is not None and before is not None else None
        roster, actions = prior.inspect_record(game)
        c, ps, ms = game_counts(game, arm)
        totals[arm].update(c)
        totals[arm].update(actions)
        elapsed[arm].extend(ms)
        predictions[arm].extend(ps)
        rows.append(dict(game=i+1, tag=game["battle_tag"], arm=arm,
                         points=1 if game["won"] else 0 if game["lost"] else .5,
                         opponent=to_id(game["opponent"]), opponent_rating=game["opponent_rating"],
                         before=before, after=after, gap=gap, change=change, roster=roster,
                         joint=c["joint"], hits=c["joint_hit"], baseline=c["shadow_joint_hit"],
                         scored_predictions=len(ps)))
        last = after
    if len(rows) != len({r["tag"] for r in rows}):
        raise ValueError("Repeated battle")
    stats = {"games": len(rows), "start": rows[0]["before"], "end": rows[-1]["after"],
             "peak_finish": max((r["after"] for r in rows if r["after"] is not None), default=None),
             # Shared account peak includes the starting rating, when known.
             "shared_peak": max((x for r in rows for x in (r["before"], r["after"]) if x is not None), default=None),
             "missing": sum(r["after"] is None for r in rows), "gaps": sum(bool(r["gap"]) for r in rows),
             "opponents": len({r["opponent"] for r in rows}), "rosters": len({r["roster"] for r in rows}),
             "arms": {}, "contrasts": {}}
    for arm in blocks.ARMS:
        group = [r for r in rows if r["arm"] == arm]
        if not group:
            continue
        opp_ratings = [r["opponent_rating"] for r in group if r["opponent_rating"] is not None]
        values = elapsed[arm]
        stats["arms"][arm] = {
            "score": float(np.mean([r["points"] for r in group])), "games": len(group),
            "mean_opponent": float(np.mean(opp_ratings)) if opp_ratings else None,
            "observed_delta": sum(r["change"] or 0 for r in group),
            "evidence": dict(totals[arm]),
            "clock": {"n": len(values), "median_ms": float(np.median(values)), "p95_ms": float(np.quantile(values, .95)),
                      "max_ms": max(values)} if values else {"n": 0},
            "prediction": prediction_summary(predictions[arm]),
            "prediction_covered": prediction_summary([r for r in predictions[arm] if r["covered"]]),
        }
        if arm != blocks.CONTROL:
            contrast = compare(rows, arm)
            if contrast is not None:
                stats["contrasts"][arm] = contrast
    return rows, stats


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--campaign", type=Path, default=blocks.ROOT)
    args = parser.parse_args()
    root = args.campaign
    records = [json.loads(line) for line in (root / "ladder.jsonl").read_text().splitlines()]
    manifest = json.loads((root / "manifest.json").read_text())
    with blocks.campaign():
        schedule = blocks.schedule()
        if list(schedule) != manifest["schedule"] or len(records) > len(schedule)*BLOCK_SIZE:
            raise ValueError("Schedule drift")
        if not records:
            raise ValueError("No completed rated games")
        rows, stats = analyze(records, schedule)
    (root / "results.json").write_text(json.dumps(stats, indent=2) + "\n")
    with (root / "ratings.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)
    print(json.dumps(stats))


if __name__ == "__main__":
    main()
