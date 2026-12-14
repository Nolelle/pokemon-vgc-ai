"""Summarize opponent switch coverage and modeled consequences in a ladder audit."""

import argparse
import json
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path

from vgc.bc.replay_supervision import _identity
from vgc.data import load_species

from vgc.rl.rust_search import _base_species_id

if __package__:
    from .compare_md_replies import missing_joint_reason
else:
    from compare_md_replies import missing_joint_reason

SCHEMA = "vgc-ladder-decision-audit-v1"
# After any of these events, a switch can belong to another phase or slot order.
SWITCH_PHASE_END = {"move", "cant", "faint", "-mega", "drag", "replace", "swap"}


def read_journal(path):
    with path.open(encoding="utf-8") as handle:
        header = json.loads(handle.readline())
        if header.get("record") != "settings" or header.get("schema") != SCHEMA:
            raise ValueError(f"{path} is not a {SCHEMA} journal")
        rows = {}
        for row in map(json.loads, handle):
            if row.get("record") != "decision":
                raise ValueError(f"Unexpected record in {path}")
            key = row["battle_tag"], row["decision_sequence"]
            if key in rows and rows[key]["status"] != "error":
                raise ValueError(f"Duplicate completed decision {key} in {path}")
            rows[key] = row
    return header, rows.values()


def early_switches(bundle, species):
    """Read candidate opening switches and their outgoing actors from public events."""
    opponent = {"p1": "p2", "p2": "p1"}[bundle["player_side"]]
    active = {opponent + "a": None, opponent + "b": None}
    turn = None
    opening = False
    interleaved = []
    switched = set()
    seen = set()
    candidates = defaultdict(dict)
    for message in bundle["messages"]:
        if len(message) < 2:
            continue
        tag = message[1]
        if tag == "turn":
            turn = int(message[2])
            opening = True
            interleaved = []
            switched.clear()
            continue
        if tag in SWITCH_PHASE_END:
            opening = False
        if len(message) < 3:
            continue
        position = message[2].partition(":")[0]
        if opening and tag.startswith("-"):
            interleaved.append(message[1:4])
        if position not in active:
            continue
        if tag in ("switch", "drag", "replace", "detailschange", "-formechange"):
            details = message[3].split(",")[0]
            identity = _identity(details, species)
            if opening and tag == "switch" and position not in switched and active[position]:
                slot = "ab".index(position[-1])
                candidates[turn][slot] = {
                    "slot": slot + 1,
                    "actor": active[position],
                    "destination": identity,
                    "destination_previously_seen": identity in seen if identity else None,
                    "prior_effects": list(interleaved),
                }
                switched.add(position)
            active[position] = details
            if identity:
                seen.add(identity)
        elif tag == "swap" and len(message) > 3 and message[3] in ("0", "1"):
            partner = opponent + "ab"[int(message[3])]
            active[position], active[partner] = active[partner], active[position]
        elif tag == "faint":
            active[position] = None
    return candidates


def replay_switch_reader(directory):
    files = defaultdict(list)
    for path in directory.glob("*.json"):
        files[path.stem].append(path)
        # A Showdown room may carry a private suffix after the numeric battle ID.
        if path.stem.count("-") > 2:
            files[path.stem.rsplit("-", 1)[0]].append(path)

    @lru_cache(maxsize=None)
    def read(tag):
        exact = directory / f"{tag}.json"
        paths = [exact] if exact.is_file() else files[tag]
        if len(paths) != 1:
            return None
        bundle = json.loads(paths[0].read_text(encoding="utf-8"))
        if bundle["battle_tag"] != tag:
            return None
        return early_switches(bundle, load_species())

    return read


def switch_slot(worlds, slot):
    legal = [w for w in worlds if w["slots"][slot]["legal_variants"]]
    searched = [w for w in legal if w["slots"][slot]["searched_variants"]]
    switch_worlds = sum(
        any(column["plan"][slot][0] == "switch" for column in w["opponent_columns"]) for w in legal
    )
    return {
        "legal_worlds": len(legal),
        "covered_worlds": len(searched),
        "any_switch_in_slot_worlds": switch_worlds,
    }


def consequence(row, threshold):
    scores = [
        {"world": w["world"], "weight": w["weight"]} | w["scores"]["search"]
        for w in row.get("counterfactuals", [])
        if "search" in w["scores"]
    ]
    flagged = [
        w
        for w in scores
        if w["omission_loss_range"] is not None and w["omission_loss_range"][0] >= threshold
    ]
    return {
        "scored_worlds": len(scores),
        "omitted_scored_worlds": sum(w["omission_loss_range"] is not None for w in scores),
        "flagged_worlds": flagged,
        "regret_at_least_threshold_worlds": sum(
            w["alternative_regret_range"][0] >= threshold for w in scores
        ),
    }


def analyze(rows, threshold, read_replay=None):
    counts = Counter()
    shapes = defaultdict(Counter)
    cases = []
    raw_only = []
    destinations = defaultdict(Counter)
    for row in rows:
        counts["decision_" + row["status"]] += 1
        if row["status"] != "ok":
            continue
        parts = row["observed_components"]
        if not parts:
            counts["no_observation"] += 1
            continue
        location = {
            key: row[key]
            for key in ("battle_tag", "session", "game", "turn", "decision_sequence", "won")
        }
        switch_slots = [i for i, part in enumerate(parts) if part["kind"] == "switch"]
        raw = read_replay(row["battle_tag"]) if read_replay else None
        raw_turn = raw.get(row["turn"], {}) if raw is not None else {}
        if read_replay:
            counts["raw_checked_turns" if raw is not None else "raw_unavailable_turns"] += 1
            for i, event in raw_turn.items():
                if i in switch_slots or not event["destination"]:
                    continue
                # A selected column proves that the switch was available. Without
                # the original label we cannot infer legality from its absence.
                hits = sum(
                    any(
                        col["plan"][i][0] == "switch"
                        and _base_species_id(col["plan"][i][1])
                        == _base_species_id(event["destination"])
                        for col in w["opponent_columns"]
                    )
                    for w in row["coverage"]
                    if w["used_in_search"]
                )
                counts["additional_switch_candidates"] += 1
                counts["additional_candidates_in_columns"] += bool(hits)
                raw_only.append(
                    location | event | {"journal_component": parts[i], "covered_setups": hits}
                )
        if not switch_slots:
            continue
        counts["switch_turns"] += 1
        worlds = [w for w in row["coverage"] if w["used_in_search"]]
        individual = []
        for i in switch_slots:
            part = parts[i]
            evidence = raw_turn.get(i)
            if read_replay:
                confirmed = evidence is not None and part["id"] == evidence["destination"]
                counts["raw_confirmed_labels" if confirmed else "raw_unconfirmed_labels"] += 1
                if not confirmed:
                    evidence = None
            slot = switch_slot(worlds, i)
            legal, covered = slot["legal_worlds"], slot["covered_worlds"]
            for counter in (counts, destinations[part["id"]]):
                counter["labeled_switches"] += 1
                counter["legal_switches"] += bool(legal)
                counter["covered_switches"] += bool(covered)
                counter["switches_legal_in_some_worlds"] += 0 < legal < len(worlds)
                counter["switches_covered_in_all_legal_worlds"] += bool(legal) and covered == legal
                counter["switches_omitted_with_other_destination_covered"] += bool(
                    legal and not covered
                ) and bool(slot["any_switch_in_slot_worlds"])
                counter["legal_switch_worlds"] += legal
                counter["covered_switch_worlds"] += covered
            if evidence and not legal:
                seen = evidence["destination_previously_seen"]
                counts["unmodeled_switch_destination_previously_seen"] += seen is True
                counts["unmodeled_switch_destination_first_reveal"] += seen is False
            individual.append(
                {"slot": i + 1, "destination": part["id"], "public_event": evidence} | slot
            )

        shape = "+".join(sorted(part["kind"] for part in parts))
        reason = (
            missing_joint_reason(worlds)
            if worlds and all(w["joint"] is not None for w in worlds)
            else "incomplete_label"
        )
        shapes[shape][reason] += 1
        legal_joint = [w for w in worlds if w["joint"] and w["joint"]["legal_variants"]]
        scores = consequence(row, threshold)
        if scores["scored_worlds"]:
            counts["scored_turns"] += 1
            flagged = len(scores["flagged_worlds"])
            counts["flagged_turns"] += bool(flagged)
            counts["flagged_turns_all_scored_worlds"] += flagged == scores["scored_worlds"]
            counts["flagged_turns_no_joint_coverage"] += bool(flagged) and reason != "covered"
            counts["flagged_worlds"] += flagged
        cases.append(
            location
            | {
                "observed_components": parts,
                "individual_switches": individual,
                "joint_coverage": reason,
                "legal_joint_worlds": len(legal_joint),
                "covered_joint_worlds": sum(
                    bool(w["joint"]["searched_variants"]) for w in legal_joint
                ),
                "searched_worlds": len(worlds),
                "preferred_play": row["search"]["top_wire"],
                "played": row["played_wire"],
            }
            | scores
        )
    return {
        "counts": counts,
        "combinations": shapes,
        "destinations": destinations,
        "switch_turns": cases,
        "early_switch_candidates_missing_from_labels": raw_only,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("journal", type=Path)
    parser.add_argument("--state-replays", type=Path, help="Check labels against public protocol")
    parser.add_argument("--threshold", type=float, default=0.20)
    args = parser.parse_args()
    if not 0 <= args.threshold <= 2:
        parser.error("--threshold must be within 0 to 2")
    if args.state_replays and not args.state_replays.is_dir():
        parser.error("--state-replays must be a directory")
    header, rows = read_journal(args.journal)
    read_replay = replay_switch_reader(args.state_replays) if args.state_replays else None
    report = analyze(rows, args.threshold, read_replay)
    print(
        json.dumps(
            {"header": header, "threshold": args.threshold} | report, indent=2, allow_nan=False
        )
    )


if __name__ == "__main__":
    main()
