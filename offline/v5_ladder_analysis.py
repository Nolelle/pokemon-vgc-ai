"""Retrospective audit of saved ladder decisions and public execution evidence.

No model inference or simulator replay is required. The prediction check is coverage
of recorded pre-decision move-set beliefs, conditional on a public observed move.
"""

from __future__ import annotations

import argparse
import json
import math
import re
from collections import Counter, defaultdict
from pathlib import Path
from statistics import median, quantiles

from vgc.bc.replay_supervision import audit_raw_log, build_supervision
from vgc.data import load_species
from vgc.damage import to_id
from vgc.replay_parse import parse_replay


def species_identity(species):
    if species is None:
        return None
    return to_id(load_species().get(species, {}).get("baseSpecies") or species)


def reconcile_calls(html, protocol):
    """Restore omitted call metadata only when every move event agrees in order."""
    lines = html.splitlines()
    indices = [i for i, line in enumerate(lines) if line.startswith("|move|")]
    moves = [line for line in protocol.splitlines() if line.startswith("|move|")]
    for i, raw in zip(indices, moves, strict=True):
        if lines[i] == raw:
            continue
        if not raw.startswith(lines[i] + "|[from] "):
            raise ValueError("Move actor, move, target or metadata mismatch")
        lines[i] = raw
    return "\n".join(lines)


def locate(log_path, original):
    path = Path(original)
    if path.exists():
        return path
    # Keep the arm directory when relocating a saved session.
    path = log_path.parent.joinpath(*path.parts[-3:])
    if not path.exists():
        raise FileNotFoundError(path)
    return path


def rates(wins, games):
    if games == 0:
        return None
    p = wins / games
    z = 1.96
    center = (p + z * z / (2 * games)) / (1 + z * z / games)
    margin = z * math.sqrt(p * (1 - p) / games + z * z / (4 * games**2))
    margin /= 1 + z * z / games
    return [p, max(0, center - margin), min(1, center + margin)]


def distribution(numbers):
    if not numbers:
        return None
    return {
        "n": len(numbers),
        "median": median(numbers),
        "p95": quantiles(numbers, n=100, method="inclusive")[94]
        if len(numbers) > 1
        else numbers[0],
        "max": max(numbers),
    }


def move_coverage(belief, move):
    """Check exact ID membership, not the probability an opponent will choose a move."""
    data = belief["moves"]
    estimated = data["estimated"].get("possibilities", [])
    coherent = belief["coherent_set_configurations"].get("possibilities", [])
    known = move in data["known"]
    return {
        "already_known": known,
        "estimated_listed": any(x["value"] == move for x in estimated),
        "highest_estimated": bool(estimated)
        and max(estimated, key=lambda x: x["probability"])["value"] == move,
        "coherent_listed": any(move in x["moves"] for x in coherent),
        "coherent_mass": sum(x["probability"] for x in coherent if move in x["moves"]),
        "coherent_available": bool(coherent),
    }


def public_turn_events(messages, cutoff, own_side):
    counts = Counter()
    evidence = []
    for message in messages[cutoff:]:
        if len(message) < 2:
            continue
        tag = message[1]
        if tag in {"turn", "win", "tie"}:
            break
        if tag not in {
            "faint",
            "cant",
            "-miss",
            "-crit",
            "-damage",
            "-heal",
            "-activate",
            "-fail",
            "move",
            "switch",
            "-sidestart",
            "-fieldstart",
            "-weather",
            "-boost",
            "-unboost",
            "-status",
        }:
            continue
        if len(message) < 3:
            continue
        actor = message[2].split(":")[0]
        if actor in {"p1a", "p1b", "p2a", "p2b"}:
            side = "ours" if actor[:2] == own_side else "opponent"
            counts[f"{side}/{tag}"] += 1
        evidence.append(message[1:])
    return dict(counts), evidence


def turn_row(decision, trace, public, audit, messages, own_side):
    notes = trace["notes"]
    matches = {row["species"]["value"]: row for row in decision["belief"]["opponent"]}
    active = decision["state"]["opponent_side"]["active_species"]
    parsed_active = [row["species"] if row else None for row in public["state"]["our"]["active"]]
    if list(map(species_identity, active)) != list(map(species_identity, parsed_active)):
        raise ValueError(f"Opponent slot mismatch on turn {decision['turn']}")
    targets = build_supervision(public, {}, audit)["targets"]
    observed = []
    uncertainty = []
    for slot, species in enumerate(active):
        if species is None:
            continue
        belief = matches.get(species)
        move, switch = targets["move"][slot], targets["switch_destination"][slot]
        row = {
            "slot": slot,
            "species": species,
            "observed_move": move,
            "observed_voluntary_switch": switch,
            "observation_status": public["action_status"][f"slot{slot}"],
        }
        if belief is not None:
            uncertainty.append(
                {
                    "species": species,
                    "unknown_move_slots": belief["moves"]["unknown_slots"],
                    "item_known": belief["item"]["status"] == "known",
                    "ability_known": belief["ability"]["status"] == "known",
                }
            )
            if move is not None:
                row["move_coverage"] = move_coverage(belief, move)
        observed.append(row)
    counts, events = public_turn_events(messages, decision["observation_cutoff"], own_side)
    return {
        "turn": decision["turn"],
        "decision_sequence": decision["decision_sequence"],
        "our_active": decision["state"]["our_side"]["active_species"],
        "opponent_active": active,
        "chosen_order": decision["chosen_order"],
        "rust": notes.get("rust_decision", {}),
        "clock": notes.get("clock"),
        "observed_opponent": observed,
        "uncertainty": uncertainty,
        "public_counts": counts,
        "public_events": events,
    }


def inspect_game(game, log_path):
    trace_path = locate(log_path, game["trace_path"])
    state_path = locate(log_path, game["state_replay_path"])
    replay_path = locate(log_path, game["replay_path"])
    trace = json.loads(trace_path.read_text())
    bundle = json.loads(state_path.read_text())
    tag = game["battle_tag"]
    side = bundle["player_side"]
    if (
        bundle["battle_tag"] != tag
        or bundle["format"] != game["format"]
        or bundle["open_team_sheets"] != "reject"
        or game["open_team_sheets"] != "reject"
        or side not in {"p1", "p2"}
        or (game["won"] == game["lost"] and (game["won"], game["lost"]) != (None, None))
    ):
        raise ValueError(f"Unexpected game identity, outcome or information contract: {tag}")
    if sum(bool(x["fallback_used"]) for x in trace) != game["fallback_count"]:
        raise ValueError(f"Fallback count mismatch: {tag}")

    protocol = "\n".join("|".join(m) for m in bundle["messages"])
    match = re.search(
        r'<script type="text/plain" class="battle-log-data">\s*(.*?)\s*</script>',
        replay_path.read_text(),
        re.S,
    )
    if not match:
        raise ValueError(f"Replay log missing: {tag}")
    html_protocol = match.group(1)
    audit = audit_raw_log(html_protocol)
    state_audit = audit_raw_log(protocol)
    restored_calls = audit != state_audit
    if restored_calls:
        html_protocol = reconcile_calls(html_protocol, protocol)
        audit = audit_raw_log(html_protocol)
    if audit != state_audit:
        raise ValueError(f"Public execution mismatch between state bundle and HTML: {tag}")
    if game["won"] is None:
        if audit["ending"] != "draw" or audit["winner"] is not None:
            raise ValueError(f"Draw mismatch: {tag}")
    elif audit["winner"] is None or (audit["winner"] == side) != game["won"]:
        raise ValueError(f"Public replay outcome mismatch: {tag}")
    parsed = parse_replay(tag, None, html_protocol)
    if parsed.fail_reason:
        raise ValueError(f"Replay parse failed: {tag}: {parsed.fail_reason}")
    public = {
        r["turn"]: r for r in parsed.records if r["player"] != side and r["decision_kind"] == "turn"
    }

    clocks, turns = [], []
    last_cutoff = -1
    for decision, entry in zip(bundle["decisions"], trace, strict=True):
        cutoff = decision["observation_cutoff"]
        if (
            entry["battle_tag"] != tag
            or entry["turn"] != decision["turn"]
            or entry["chosen_order"] != decision["chosen_order"]
            or not last_cutoff <= cutoff <= len(bundle["messages"])
        ):
            raise ValueError(f"Trace/state mismatch: {tag}")
        last_cutoff = cutoff
        clocks.append(
            {
                "phase": decision["phase"],
                "turn": decision["turn"],
                "clock": entry["notes"].get("clock"),
                "fallback": entry["fallback_used"],
                "rust": entry["notes"].get("rust_decision", {}),
            }
        )
        if decision["phase"] == "move":
            turns.append(
                turn_row(decision, entry, public[decision["turn"]], audit, bundle["messages"], side)
            )
    if len({r["turn"] for r in turns}) != len(turns):
        raise ValueError(f"Multiple move decisions for one completed turn: {tag}")
    return {
        "battle_tag": tag,
        "arm": trace_path.parent.parent.name,
        "player_side": side,
        "opponent": game["opponent"],
        "rating": game["rating"],
        "opponent_rating": game["opponent_rating"],
        "won": game["won"],
        "checkpoint_sha256": game.get("checkpoint_sha256"),
        "policy": game["policy"],
        "session_id": game["session_id"],
        "turns": turns,
        "decisions": clocks,
        "ending": audit["ending"],
        "leads": audit["preview"],
        "loss_classification": game.get("loss_classification"),
        "replay_verified": True,
        "restored_call_metadata": restored_calls,
    }


def summaries(games):
    turns = [t for g in games for t in g["turns"]]
    decisions = [d for g in games for d in g["decisions"]]
    coverage = [
        r["move_coverage"] for t in turns for r in t["observed_opponent"] if "move_coverage" in r
    ]
    new = [r for r in coverage if not r["already_known"]]
    coherent = [r for r in new if r["coherent_available"]]
    uncertain = [x for t in turns for x in t["uncertainty"]]
    search = [t for t in turns if "search_overrode_policy" in t["rust"]]
    overridden = [t for t in search if t["rust"]["search_overrode_policy"]]
    clocks = [d["clock"] for d in decisions if d["clock"] is not None]
    ratings = [g["opponent_rating"] for g in games if g["opponent_rating"] is not None]
    counts = Counter()
    for t in turns:
        counts.update(t["public_counts"])

    return {
        "games": len(games),
        "draws": sum(g["won"] is None for g in games),
        "wins": sum(g["won"] is True for g in games),
        "win_rate_wilson95": rates(sum(g["won"] is True for g in games), len(games)),
        "opponent_rating_median": median(ratings) if ratings else None,
        "decisions": len(decisions),
        "move_turns": len(turns),
        "fallbacks": sum(d["fallback"] for d in decisions),
        "clock_missing": len(decisions) - len(clocks),
        "clock_over_budget": sum(c["elapsed_ms"] > c["budget_s"] * 1000 for c in clocks),
        "elapsed_ms_by_phase": {
            phase: distribution(
                [d["clock"]["elapsed_ms"] for d in decisions if d["phase"] == phase and d["clock"]]
            )
            for phase in sorted({d["phase"] for d in decisions})
        },
        "search_overrides": len(overridden),
        "search_override_denominator": len(search),
        "budget_trimmed_move_turns": sum(bool(t["rust"].get("budget_trimmed")) for t in turns),
        "search_selected_probability": distribution(
            [t["rust"]["top_prob"] for t in search if "top_prob" in t["rust"]]
        ),
        "search_value": distribution(
            [t["rust"]["search_value"] for t in search if "search_value" in t["rust"]]
        ),
        "public_counts": dict(counts),
        "executed_move_labels_with_belief": len(coverage),
        "executed_move_labels": sum(
            r["observed_move"] is not None for t in turns for r in t["observed_opponent"]
        ),
        "observed_voluntary_switch_labels": sum(
            r["observed_voluntary_switch"] is not None
            for t in turns
            for r in t["observed_opponent"]
        ),
        "unrevealed_move_labels": len(new),
        "unrevealed_move_estimated_listed": sum(r["estimated_listed"] for r in new),
        "unrevealed_move_highest_estimated": sum(r["highest_estimated"] for r in new),
        "unrevealed_move_with_coherent_prior": len(coherent),
        "unrevealed_move_coherent_listed": sum(r["coherent_listed"] for r in coherent),
        "active_slots_with_belief": len(uncertain),
        "mean_unknown_move_slots": (
            sum(x["unknown_move_slots"] for x in uncertain) / len(uncertain) if uncertain else None
        ),
        "unknown_item_slots": sum(not x["item_known"] for x in uncertain),
        "unknown_ability_slots": sum(not x["ability_known"] for x in uncertain),
    }


def analyze(log_path):
    games = []
    seen = set()
    for line in log_path.read_text().splitlines():
        if not line.strip():
            continue
        game = json.loads(line)
        if game["battle_tag"] in seen:
            raise ValueError(f"Duplicate battle: {game['battle_tag']}")
        seen.add(game["battle_tag"])
        games.append(inspect_game(game, log_path))
    arms = defaultdict(list)
    for game in games:
        arms[game["arm"]].append(game)
    return {
        "schema": "vgc-v5-ladder-analysis-v1",
        "log_path": str(log_path),
        "games": games,
        "arms": {
            arm: {
                "all": summaries(records),
                **{
                    outcome: summaries(subset)
                    for outcome, won in (("win", True), ("loss", False))
                    if (subset := [g for g in records if g["won"] == won])
                },
            }
            for arm, records in arms.items()
        },
        "opponent_reply_accuracy": None,
        "opponent_reply_accuracy_reason": (
            "Saved traces lack predicted opponent choice distributions. Public executed moves are "
            "partial labels and may differ from submitted choices. Coverage measures set beliefs."
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder-log", type=Path, default=Path("runs/ladder-v5c-ab/ladder.jsonl"))
    parser.add_argument("--out", type=Path, default=Path("runs/v5_ladder_analysis/report.json"))
    args = parser.parse_args()
    result = analyze(args.ladder_log)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2, sort_keys=True, allow_nan=False) + "\n")
    print(json.dumps(result["arms"], indent=2))
    print(f"Verified {len(result['games'])} games. Per-turn evidence: {args.out}")


if __name__ == "__main__":
    main()
