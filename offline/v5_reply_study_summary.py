"""Aggregate V5 reply coverage by observed component, sampled world, and matched control."""

import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path
from statistics import mean

from offline import audit_ladder_decisions as audit
from offline.v5_ladder_analysis import locate


def targets(rows, world_key="worlds"):
    """Yield one target per observable slot and per fully labelled joint decision."""
    for row in rows:
        if row["status"] != "ok":
            continue
        worlds = [world for world in row[world_key] if world["used"]]
        if not worlds:
            continue
        for i, component in enumerate(row["components"]):
            if component["kind"] != "unknown":
                yield row, component["kind"], i, worlds, [world["slots"][i] for world in worlds]
        if all(p["kind"] != "unknown" for p in row["components"]):
            yield row, "joint", None, worlds, [world["joint"] for world in worlds]


def summarize(rows, world_key="worlds"):
    result = defaultdict(list)
    for row, kind, slot, worlds, labels in targets(rows, world_key):
        keys = labels[0].keys()
        total = sum(world["weight"] for world in worlds)
        mass = {key: sum(world["weight"] for world, label in zip(worlds, labels, strict=True)
                         if label[key] > 0) / total for key in keys}
        any_world = {key: any(label[key] > 0 for label in labels) for key in keys}
        if not any_world["legal"]:
            reason = "absent_from_legal_worlds"
            if kind == "move" and not any(w["move_in_request"][slot] for w in worlds):
                reason = "move_absent_from_request"
            elif kind == "switch" and not any(w["switch_species_present"][slot] for w in worlds):
                reason = "switch_destination_absent_from_roster"
        elif any_world["selected"]:
            reason = "covered"
        elif any_world["fetched"]:
            reason = "eight_column_pruning"
        else:
            reason = "twenty_four_pair_fetch"
        result[kind].append({"any": any_world, "mass": mass, "reason": reason})
    return {
        kind: {
            "n": len(examples),
            "any_world_count": {key: sum(e["any"][key] for e in examples) for key in examples[0]["any"]},
            "mean_world_mass": {key: mean(e["mass"][key] for e in examples) for key in examples[0]["mass"]},
            "miss_partition": dict(Counter(e["reason"] for e in examples)),
        }
        for kind, examples in result.items()
    }


def matched_controls(rows):
    """Pair coverage improvements on the enriched sample, preserving the same label."""
    rows = [row for row in rows if row["status"] == "ok" and row.get("full_columns_match", True)]
    result = defaultdict(Counter)
    for row, kind, slot, worlds, labels in targets(rows):
        baseline = any(label["selected"] > 0 for label in labels)
        result[kind]["n"] += 1
        for key in ("diverse24", "diverse_full", "wide"):
            control = any(label[key] > 0 for label in labels)
            result[kind][f"{key}_gain"] += int(control and not baseline)
            result[kind][f"{key}_loss"] += int(baseline and not control)
        v4 = [world for world in row["v4_worlds"] if world["used"]]
        labels4 = [world["slots"][slot] if slot is not None else world["joint"] for world in v4]
        control = any(label["selected"] > 0 for label in labels4)
        result[kind]["v4_gain"] += int(control and not baseline)
        result[kind]["v4_loss"] += int(baseline and not control)
    return {key: dict(value) for key, value in result.items()}


def read_rows(path):
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    if len({audit.decision_key(row) for row in rows}) != len(rows):
        raise ValueError(f"duplicate decision rows in {path}")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/v5_reply_study"))
    parser.add_argument("--ladder-log", type=Path, default=Path("runs/ladder-v5c-ab/ladder.jsonl"))
    args = parser.parse_args()
    rows = read_rows(args.out / "rows.jsonl")
    sample = read_rows(args.out / "sample_rows.jsonl")
    games = [game for game in map(json.loads, args.ladder_log.read_text().splitlines())
             if game["policy"] == "rust-search" and game.get("policy_arch") == "v5"]
    if {r["battle_tag"] for r in rows} != {g["battle_tag"] for g in games}:
        raise ValueError("coverage run does not contain every Arm C battle")
    initial_tags = {g["battle_tag"] for g in games[:5]}
    ordinary = [r for r in rows if r["status"] == "ok"]
    statuses = Counter(row["status"] for row in rows)
    expected = {
        (game["battle_tag"], i)
        for game in games
        for i, decision in enumerate(audit.read_json(locate(args.ladder_log, game["state_replay_path"]))["decisions"])
        if decision["phase"] == "move"
    }
    if expected != {audit.decision_key(row) for row in rows}:
        raise ValueError("coverage run has missing or unexpected move decisions")
    files = {
        g["battle_tag"]: {field: audit.checkpoint_sha256(locate(args.ladder_log, g[field]))
                          for field in ("state_replay_path", "trace_path")}
        for g in games
    }
    full = [row for row in sample if row["status"] == "ok"]
    sample_ids = json.loads((args.out / "sample.json").read_text())
    if {(tag, index) for tag, index in sample_ids.items()} != {audit.decision_key(row) for row in sample}:
        raise ValueError("sample does not match its manifest")
    result = {
        "schema": "vgc-v5-reply-coverage-v1",
        "source_log_sha256": audit.checkpoint_sha256(args.ladder_log),
        "source_identity": audit.source_identity(),
        "script_sha256": {name: audit.checkpoint_sha256(Path("offline") / name)
                          for name in ("v5_reply_study.py", "v5_reply_study_summary.py")},
        "checkpoint_sha256": {
            "v5": sorted({g["checkpoint_sha256"] for g in games}),
            "v4": sorted({g["checkpoint_sha256"] for g in map(json.loads, args.ladder_log.read_text().splitlines())
                          if g["policy"] == "rust-search" and not g.get("policy_arch")}),
        },
        "input_files": files,
        "statuses": dict(statuses),
        "exclusions": dict(Counter(row["reason"] for row in rows if row["status"] != "ok")),
        "belief_hash_matches": sum(row["belief_hash_matches"] for row in ordinary),
        "ambiguous_slots": sum(p["kind"] == "unknown" for row in ordinary for p in row["components"]),
        "sampled_worlds": sum(len(row["worlds"]) for row in ordinary),
        "used_worlds": sum(world["used"] for row in ordinary for world in row["worlds"]),
        "normal": summarize(rows),
        "resumed_only": summarize([row for row in rows if row["battle_tag"] not in initial_tags]),
        "wins": summarize([row for row in rows if row["won"] is True]),
        "losses": summarize([row for row in rows if row["won"] is False]),
        "sample_statuses": dict(Counter(row["status"] for row in sample)),
        "full_columns_match": sum(row["full_columns_match"] for row in full),
        "sample_switch_turns": sum(any(p["kind"] == "switch" for p in row["components"]) for row in full),
        "sample_mean_ms": mean(row["full_elapsed_ms"] for row in full),
        "sample_v5": summarize(sample),
        "sample_v4": summarize(sample, "v4_worlds"),
        "sample_controls": matched_controls(sample),
    }
    wide_path = args.out / "wide_rows.jsonl"
    if wide_path.exists():
        wide = read_rows(wide_path)
        by_key = {audit.decision_key(row): row for row in rows}
        if set(by_key) != {audit.decision_key(row) for row in wide}:
            raise ValueError("wide scan is incomplete")
        matches = 0
        for row in wide:
            baseline = by_key[audit.decision_key(row)]
            if row["status"] != baseline["status"]:
                raise ValueError(f"wide scan changed status: {audit.decision_key(row)}")
            if row["status"] != "ok":
                continue
            for current, original in zip(row["worlds"], baseline["worlds"], strict=True):
                if any(current[key] != original[key] for key in (
                    "used", "weight", "kind", "selected_wires", "own_wires", "fetched",
                )):
                    raise ValueError(f"wide scan changed incumbent rank: {audit.decision_key(row)}")
            for current, v4 in zip(row["worlds"], row["v4_worlds"], strict=True):
                if any(current[key] != v4[key] for key in (
                    "used", "weight", "kind", "move_in_request", "switch_species_present",
                )) or current["counts"]["legal"] != v4["counts"]["legal"]:
                    raise ValueError(f"V4 board hypotheses changed: {audit.decision_key(row)}")
            matches += 1
        result.update(
            wide_columns_match=matches,
            wide_v5=summarize(wide),
            wide_v4=summarize(wide, "v4_worlds"),
            wide_controls=matched_controls(wide),
        )
    (args.out / "summary.json").write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps({key: value for key, value in result.items() if key != "input_files"}, indent=2))


if __name__ == "__main__":
    main()
