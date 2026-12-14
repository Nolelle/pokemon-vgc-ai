"""Compare two full decision audits, counting actual observations once across worlds."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean, median

MOVES = Path(__file__).resolve().parents[1] / "data/champions/moves.json"


def read_run(path):
    with path.open() as handle:
        header = json.loads(next(handle))
        if header["record"] != "settings" or header["settings"]["coverage_only"]:
            raise ValueError("Expected a full ladder audit with counterfactuals")
        rows = {}
        for row in map(json.loads, handle):
            key = row["battle_tag"], row["decision_sequence"]
            if key in rows and rows[key]["status"] != "error":
                raise ValueError(f"Duplicate decision {key}")
            if row["record"] != "decision":
                raise ValueError("Unexpected journal record")
            rows[key] = row
    return header, rows


def paired_runs(base, trial):
    header, left = read_run(base)
    other, right = read_run(trial)
    experiment = other["source"].pop("experiment")
    if header != other or left.keys() != right.keys() or not left:
        raise ValueError("Unmatched settings, sources or decisions")
    pairs = []
    for key, a in left.items():
        b = right[key]
        if "error" in (a["status"], b["status"]):
            raise ValueError(f"Retry failed decision {key} before comparing")
        fields = (
            "status",
            "reason",
            "won",
            "session",
            "turn",
            "game",
            "played_wire",
            "observed_components",
            "replay_verification",
            "live_checkpoint_matches",
        )
        if any(a.get(k) != b.get(k) for k in fields):
            raise ValueError(f"Different replay or label for {key}")
        if a["status"] == "ok":
            if [x["wire"] for x in a["search"]["actions"]] != [
                x["wire"] for x in b["search"]["actions"]
            ] or a["raw"].get("wire") != b["raw"].get("wire"):
                raise ValueError(f"Our candidates or raw choice changed for {key}")
            pairs.append((a, b))
    return header, experiment, len(left), pairs


def legal_signature(world):
    def count(plan):
        return None if plan is None else (plan["legal_variants"], plan.get("move_in_request"))

    return (
        world["world"],
        world["weight"],
        world["used_in_search"],
        [count(slot) for slot in world["slots"]],
        count(world["joint"]),
    )


def record_hits(groups, labels, plans):
    """Each input pair of plans represents the same observation in one possible world."""
    legal = [(a, b) for a, b in plans if a["legal_variants"]]
    for label in labels:
        group = groups[label]
        group["observed"] += 1
        if not legal:
            continue
        group["legal"] += 1
        before = any(a["searched_variants"] for a, b in legal)
        after = any(b["searched_variants"] for a, b in legal)
        group["baseline"] += before
        group["trial"] += after
        group["gained"] += after and not before
        group["lost"] += before and not after
        group["legal_worlds"] += len(legal)
        for a, b in legal:
            group["baseline_worlds"] += bool(a["searched_variants"])
            group["trial_worlds"] += bool(b["searched_variants"])


def missing_joint_reason(worlds):
    """Distinguish absent components from a missing combination in a legal world."""
    legal = [w for w in worlds if w["joint"]["legal_variants"]]
    if not legal:
        return "not_legal"
    if any(w["joint"]["searched_variants"] for w in legal):
        return "covered"
    if any(all(slot["searched_variants"] for slot in w["slots"]) for w in legal):
        return "separate_only"
    return "missing_component"


def compare(pairs, moves, threshold):
    counts = Counter()
    groups = defaultdict(Counter)
    joint_reasons = defaultdict(Counter)
    examples = []
    changes = []
    for a, b in pairs:
        worlds = []
        for x, y in zip(a.get("coverage", []), b.get("coverage", []), strict=True):
            if legal_signature(x) != legal_signature(y):
                raise ValueError(f"Different world evidence for {a['battle_tag']} turn {a['turn']}")
            if x["used_in_search"]:
                worlds.append((x, y))
                counts["different_width_worlds"] += len(x["opponent_columns"]) != len(
                    y["opponent_columns"]
                )
        counts["changed_pick"] += a["search"]["top_wire"] != b["search"]["top_wire"]
        counts["worlds"] += len(worlds)
        for i, component in enumerate(a["observed_components"] or []):
            kind = component["kind"]
            if kind not in ("move", "switch"):
                counts[kind] += 1
                continue
            labels = [kind]
            if kind == "move":
                move = component["id"]
                labels.extend([moves.get(move, {}).get("category", "unclassified"), "move/" + move])
            record_hits(groups, labels, [(x["slots"][i], y["slots"][i]) for x, y in worlds])
        if worlds and worlds[0][0]["joint"] is not None:
            record_hits(groups, ["joint"], [(x["joint"], y["joint"]) for x, y in worlds])
            for i, label in enumerate(("baseline", "trial")):
                reason = missing_joint_reason([pair[i] for pair in worlds])
                joint_reasons[label][reason] += 1

        bounds = []
        danger = [[], []]
        for x, y in zip(a.get("counterfactuals", []), b.get("counterfactuals", []), strict=True):
            if any(x[k] != y[k] for k in ("world", "weight", "reply_variants", "own_alternatives")):
                raise ValueError("Unmatched counterfactuals")
            if not all("search" in z["scores"] for z in (x, y)):
                counts["unscored_worlds"] += 1
                continue
            for flags, item in zip(danger, (x, y), strict=True):
                loss = item["scores"]["search"]["omission_loss_range"]
                flags.append(loss is not None and loss[0] >= threshold)
            if a["search"]["top_wire"] == b["search"]["top_wire"]:
                bounds.append((x["weight"], 0, 0))
            else:
                # Targets are unresolved. Difference of extrema gives conservative bounds.
                lo, hi = x["scores"]["search"]["value_range"]
                new_lo, new_hi = y["scores"]["search"]["value_range"]
                bounds.append((x["weight"], new_lo - hi, new_hi - lo))
        if not bounds:
            continue
        counts["scored"] += 1
        for label, flags in zip(("baseline", "trial"), danger, strict=True):
            counts[label + "_danger_any_world"] += any(flags)
            counts[label + "_danger_every_world"] += all(flags)
        if any(danger[0]) or any(danger[1]):
            examples.append(
                {k: a[k] for k in ("session", "game", "turn", "won", "observed_components")}
                | {"flagged_worlds": [sum(f) for f in danger], "scored_worlds": len(bounds)}
            )
        total = sum(w for w, _, _ in bounds)
        if total <= 0:
            counts["zero_weight"] += 1
            continue
        lower, upper = (sum(r[0] * r[i] for r in bounds) / total for i in (1, 2))
        changes.append((lower, upper))
        if a["search"]["top_wire"] != b["search"]["top_wire"]:
            counts["changed_scored"] += 1
            counts["higher"] += lower > 0
            counts["lower"] += upper < 0
    return {
        "decisions": len(pairs),
        "games": len({a["battle_tag"] for a, b in pairs}),
        "counts": counts,
        "coverage": groups,
        "joint_reasons": joint_reasons,
        "danger_examples": examples,
        "mean_value_change_bounds": [mean(col) for col in zip(*changes)] if changes else None,
        "median_search_ms": [
            median(pair[i]["search"]["elapsed_ms"] for pair in pairs) for i in (0, 1)
        ]
        if pairs
        else [],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("trial", type=Path)
    parser.add_argument("--threshold", type=float, default=0.2)
    args = parser.parse_args()
    header, experiment, n, pairs = paired_runs(args.baseline, args.trial)
    moves = json.loads(MOVES.read_text())
    report = {
        "header": header,
        "experiment": experiment,
        "total": n,
        "excluded": n - len(pairs),
        "threshold": args.threshold,
        "overall": compare(pairs, moves, args.threshold),
    }
    for name, won in (("win", True), ("loss", False)):
        report[name] = compare([p for p in pairs if p[0]["won"] is won], moves, args.threshold)
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    main()
