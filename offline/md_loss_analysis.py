"""Compare early ladder losses with wins against the same players and visible rosters."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter, defaultdict
from itertools import islice
from pathlib import Path
from statistics import mean

if __package__:
    from .compare_md_replies import missing_joint_reason, read_run
else:
    from compare_md_replies import missing_joint_reason, read_run

SESSIONS = ("20261209T195951Z", "20261210T003620Z")
EARLY_TURNS = 3
VALUE_DROP = 0.30
SCORE_GAP = 0.20
PUBLIC_EVENTS = {
    "faint",
    "cant",
    "-miss",
    "-crit",
    "move",
    "switch",
    "-start",
    "-sidestart",
    "-activate",
    "-damage",
    "-fieldend",
    "-fieldstart",
    "-heal",
}
GAME_METRICS = (
    "knockout_deficit",
    "opening_value_decline",
    "action_denied",
    "own_move_missed",
    "critical_hit_received",
    "voluntary_switch",
    "joint_reply_missing",
    "costly_omission",
    "played_action_regret",
    "search_alternative_gap",
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def sha256(path):
    with path.open("rb") as handle:
        return hashlib.file_digest(handle, "sha256").hexdigest()


def locate(original, ladder_dir, subdir):
    path = Path(original)
    return path if path.exists() else ladder_dir / subdir / path.name


def actor_side(actor):
    head = actor.partition(":")[0]
    return head[:2] if head in {"p1a", "p1b", "p2a", "p2b"} else None


def turn_events(messages, cutoff, own_side):
    """Read public execution and results after the decision. Never infer submitted orders."""
    events = Counter()
    evidence = []
    for message in islice(messages, cutoff, None):
        if len(message) < 2:
            continue
        tag = message[1]
        if tag in {"turn", "win", "tie"}:
            break
        if tag not in PUBLIC_EVENTS or len(message) < 3:
            continue
        side = actor_side(message[2])
        if side is None and tag not in {"-fieldend", "-fieldstart", "-sidestart"}:
            continue
        side_label = ("ours" if side == own_side else "opponent") if side else None
        if tag in {"faint", "cant", "-miss", "-crit"}:
            events[f"{side_label}/{tag}"] += 1
        evidence.append(message[1:5])
    return dict(events), evidence


def weighted_bounds(weighted):
    weight = sum(w for w, _, _ in weighted)
    if weight <= 0:
        return None
    return [sum(r[0] * r[i] for r in weighted) / weight for i in (1, 2)]


def modeled_evidence(row):
    worlds = [w for w in row.get("coverage", ()) if w["used_in_search"] and w["joint"] is not None]
    joint = missing_joint_reason(worlds) if worlds else "incomplete_label"
    scored, cases = [], []
    for world in row.get("counterfactuals", ()):
        if (played := world["scores"].get("played")) is None:
            continue
        omitted = played["omission_loss_range"]
        weight = world["weight"]
        regret = played["alternative_regret_range"]
        cases.append((weight, *regret))
        record = {
            "world": world["world"],
            "weight": weight,
            "played_regret": regret,
            "played_omission_loss": omitted,
        }
        if (search := world["scores"].get("search")) is not None:
            if row["played_wire"] == row["search"]["top_wire"]:
                record["search_vs_played"] = [0.0, 0.0]
            else:
                lo, hi = played["value_range"]
                new_lo, new_hi = search["value_range"]
                # Unresolved targets can differ. Difference of extrema is conservative.
                record["search_vs_played"] = [new_lo - hi, new_hi - lo]
        scored.append(record)
    flags = [
        w for w in scored if w["played_omission_loss"] and w["played_omission_loss"][0] >= SCORE_GAP
    ]
    comparisons = [(w["weight"], *w["search_vs_played"]) for w in scored if "search_vs_played" in w]
    return {
        "joint_reply": joint,
        "legal_worlds": sum(bool(w["joint"]["legal_variants"]) for w in worlds),
        "scored_played_worlds": len(scored),
        "scored_played_weight": sum(w["weight"] for w in scored),
        "costly_omission_worlds": len(flags),
        "costly_omission_weight": sum(w["weight"] for w in flags),
        "omission_worst_lower_bound": max(
            (w["played_omission_loss"][0] for w in flags), default=None
        ),
        "played_regret_bound": weighted_bounds(cases),
        "search_vs_played_worlds": len(comparisons),
        "search_vs_played_bound": weighted_bounds(comparisons),
    }


def verify_row(row, game, decision):
    key = game["battle_tag"], decision["decision_sequence"]
    if (
        row["status"] != "ok"
        or row["session"] != game["session_id"]
        or row["turn"] != decision["turn"]
        or row["won"] != game["won"]
        or row["public_log_won"] != game["won"]
        or row["ending"] != "played_out"
        or row["played_wire"] != decision["chosen_order_wire"]
        or row["replay_verification"]["changed_fields"]
        or not row["live_checkpoint_matches"]
    ):
        raise ValueError(f"Replay decision and audit evidence do not match for {key}")


def game_record(game, bundle, trace, rows):
    tag = game["battle_tag"]
    side = bundle["player_side"]
    if (
        bundle["battle_tag"] != tag
        or bundle["format"] != game["format"]
        or side not in {"p1", "p2"}
        or bundle["open_team_sheets"] != "reject"
        or game["won"] == game["lost"]
    ):
        raise ValueError(f"Unexpected game metadata for {tag}")
    decisions = bundle["decisions"]
    if len(trace) != len(decisions) or decisions[0]["phase"] != "team_preview":
        raise ValueError(f"Missing preview, trace or decision in {tag}")
    clocks = Counter()
    turns, game_numbers = [], set()
    for decision, entry in zip(decisions, trace, strict=True):
        if (
            entry["battle_tag"] != tag
            or entry["turn"] != decision["turn"]
            or entry["chosen_order"] != decision["chosen_order"]
        ):
            raise ValueError(f"Trace and decision do not match for {tag}")
        clock = entry["notes"].get("clock")
        clocks["decisions"] += 1
        clocks["fallbacks"] += bool(entry["fallback_used"])
        clocks["missing_clock"] += clock is None
        clocks["over_budget"] += (
            clock is not None and clock["elapsed_ms"] > 1000 * clock["budget_s"]
        )
        if decision["phase"] != "move":
            continue
        row = rows.pop((tag, decision["decision_sequence"]))
        verify_row(row, game, decision)
        game_numbers.add(row["game"])
        state = decision["state"]
        counts, public = turn_events(bundle["messages"], decision["observation_cutoff"], side)
        turns.append(
            {
                "turn": row["turn"],
                "decision_sequence": decision["decision_sequence"],
                "active": {
                    "ours": state["our_side"]["active_species"],
                    "opponent": state["opponent_side"]["active_species"],
                },
                "raw_value": row["raw"]["value"],
                "search_value": row["search"]["value"],
                "replay_belief_matched": row["replay_verification"]["recorded_belief_hash_matches"],
                "played": row["played_wire"],
                "search_preferred": row["search"]["top_wire"],
                "observed_components": row["observed_components"],
                "public_counts": counts,
                "public_events": public,
                **modeled_evidence(row),
            }
        )
    if clocks["fallbacks"] != game["fallback_count"]:
        raise ValueError(f"Trace fallback count differs from the ladder log for {tag}")
    if len(game_numbers) != 1 or [t["turn"] for t in turns] != list(range(1, game["turns"] + 1)):
        raise ValueError(f"Expected a single recorded choice each move turn in {tag}")
    for t, nxt in zip(turns, turns[1:]):
        t["raw_value_change"] = nxt["raw_value"] - t["raw_value"]
    return {
        "battle_tag": tag,
        "game": game_numbers.pop(),
        "session": game["session_id"],
        "opponent": game["opponent"],
        "opponent_rating": game["opponent_rating"],
        "won": game["won"],
        "preview_roster": sorted(decisions[0]["state"]["opponent_preview_species"]),
        "preview_played": decisions[0]["chosen_order_wire"],
        "our_bring": sorted(
            p["base_species_id"]
            for p in next(d for d in decisions if d["phase"] == "move")["state"]["our_side"][
                "pokemon"
            ]
            if p["selected_in_preview"]
        ),
        "clocks": dict(clocks),
        "turns": turns,
    }


def any_assessed(items):
    present = [item for item in items if item is not None]
    return any(present) if present else None


def opening_metrics(game):
    opening = game["turns"][:EARLY_TURNS]
    complete = len(game["turns"]) > EARLY_TURNS
    counts = Counter()
    for t in opening:
        counts.update(t["public_counts"])
    return {
        "knockout_deficit": counts["ours/faint"] > counts["opponent/faint"] if complete else None,
        "opening_value_decline": (
            game["turns"][EARLY_TURNS]["raw_value"] - opening[0]["raw_value"] <= -VALUE_DROP
            if complete
            else None
        ),
        "action_denied": bool(counts["ours/cant"]) if complete else None,
        "own_move_missed": bool(counts["ours/-miss"]) if complete else None,
        "critical_hit_received": bool(counts["ours/-crit"]) if complete else None,
        "voluntary_switch": (
            any("switch" in t["played"].removeprefix("/choose ").split() for t in opening)
            if complete
            else None
        ),
        "joint_reply_missing": any_assessed(
            t["joint_reply"] != "covered" if t["legal_worlds"] else None for t in opening
        ),
        "costly_omission": any_assessed(
            bool(t["costly_omission_worlds"]) if t["scored_played_worlds"] else None
            for t in opening
        ),
        "played_action_regret": any_assessed(
            t["played_regret_bound"][0] >= SCORE_GAP if t["played_regret_bound"] else None
            for t in opening
        ),
        "search_alternative_gap": any_assessed(
            t["search_vs_played_bound"][0] >= SCORE_GAP if t["search_vs_played_bound"] else None
            for t in opening
        ),
    }


def comparable_groups(games, *, same_lead=False):
    """Keep every loss and win in each exact observed matchup with both outcomes."""
    groups = defaultdict(list)
    for game in games:
        lead = tuple(sorted(game["turns"][0]["active"]["opponent"])) if same_lead else ()
        groups[(game["opponent"].casefold(), tuple(game["preview_roster"]), lead)].append(game)
    return [items for items in groups.values() if len({g["won"] for g in items}) == 2]


def metric_counts(games, metric):
    counts = {"loss": {"flagged": 0, "eligible": 0}, "win": {"flagged": 0, "eligible": 0}}
    for game in games:
        value = game["opening"][metric]
        if value is not None:
            outcome = counts["win" if game["won"] else "loss"]
            outcome["flagged"] += bool(value)
            outcome["eligible"] += 1
    return counts


def count_difference(counts):
    loss, win = counts["loss"], counts["win"]
    if loss["eligible"] and win["eligible"]:
        return loss["flagged"] / loss["eligible"] - win["flagged"] / win["eligible"]
    return None


def matched_metric(groups, metric):
    by_opponent = defaultdict(list)
    for group in groups:
        counts = metric_counts(group, metric)
        if (difference := count_difference(counts)) is not None:
            by_opponent[group[0]["opponent"].casefold()].append(
                (counts["loss"]["eligible"], difference)
            )
    estimates = {
        name: sum(w * d for w, d in items) / sum(w for w, _ in items)
        for name, items in by_opponent.items()
    }
    leave_one_out = (
        [mean(d for name, d in estimates.items() if name != excluded) for excluded in estimates]
        if len(estimates) > 1
        else []
    )
    return {
        "counts": metric_counts([g for group in groups for g in group], metric),
        "matched_strata": sum(map(len, by_opponent.values())),
        "equal_opponent_loss_minus_win": mean(estimates.values()) if estimates else None,
        "leave_one_opponent_out_range": [min(leave_one_out), max(leave_one_out)]
        if leave_one_out
        else None,
        "by_opponent_difference": estimates,
    }


def turn_counts(games):
    counts = Counter()
    for game in games:
        for t in game["turns"]:
            counts["turns"] += 1
            counts["joint/" + t["joint_reply"]] += 1
            counts["scored_played"] += bool(t["scored_played_worlds"])
            counts["costly_omission_any"] += bool(t["costly_omission_worlds"])
            counts["costly_omission_all_scored"] += (
                0 < t["costly_omission_worlds"] == t["scored_played_worlds"]
            )
            counts["played_action_regret"] += (
                t["played_regret_bound"] is not None and t["played_regret_bound"][0] >= SCORE_GAP
            )
    return dict(counts)


def rank_opening_turns(games):
    rankings = {"value_drop": [], "played_regret": [], "omission_loss": []}
    for game in games:
        for t in game["turns"][:EARLY_TURNS]:
            scores = {
                "value_drop": -t["raw_value_change"] if "raw_value_change" in t else None,
                "played_regret": t["played_regret_bound"][0] if t["played_regret_bound"] else None,
                "omission_loss": t["omission_worst_lower_bound"],
            }
            for metric, score in scores.items():
                if score is not None and score > 0:
                    rankings[metric].append(
                        {
                            "battle_tag": game["battle_tag"],
                            "session": game["session"],
                            "game": game["game"],
                            "turn": t["turn"],
                            "score": score,
                        }
                    )
    return {k: sorted(rows, key=lambda r: -r["score"]) for k, rows in rankings.items()}


def summarize(games):
    matched = comparable_groups(games)
    same_lead = comparable_groups(games, same_lead=True)
    for game in games:
        game["opening"] = opening_metrics(game)
        game["exact_match_win_controls"] = [
            g["battle_tag"]
            for group in matched
            if game in group
            for g in group
            if g["won"] and not game["won"]
        ]
    metrics = {
        m: {
            "all": metric_counts(games, m),
            "loss_minus_win": count_difference(metric_counts(games, m)),
            "matched": matched_metric(matched, m),
            "matched_opponent_lead": matched_metric(same_lead, m),
        }
        for m in GAME_METRICS
    }
    return {
        "metrics": metrics,
        "opening_ranking_by_matched_difference": sorted(
            (
                m
                for m in metrics
                if metrics[m]["matched"]["equal_opponent_loss_minus_win"] is not None
            ),
            key=lambda m: -metrics[m]["matched"]["equal_opponent_loss_minus_win"],
        ),
        "ranked_opening_turns": {
            outcome: rank_opening_turns([g for g in games if g["won"] == won])
            for outcome, won in (("loss", False), ("win", True))
        },
        "turn_counts": {
            outcome: turn_counts([g for g in games if g["won"] == won])
            for outcome, won in (("loss", False), ("win", True))
        },
        "early_turn_counts": {
            outcome: turn_counts(
                [{**g, "turns": g["turns"][:EARLY_TURNS]} for g in games if g["won"] == won]
            )
            for outcome, won in (("loss", False), ("win", True))
        },
        "matches": [[[g["battle_tag"], g["won"]] for g in group] for group in matched],
        "same_lead_matches": [[[g["battle_tag"], g["won"]] for g in group] for group in same_lead],
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ladder-log", type=Path, default=Path("runs/ladder.jsonl"))
    p.add_argument("--ladder-dir", type=Path, default=Path("runs/ladder"))
    p.add_argument("--journal", type=Path, default=Path("runs/md_decisions.jsonl"))
    p.add_argument("--sessions", nargs="+", default=SESSIONS)
    p.add_argument("--out", type=Path, required=True)
    args = p.parse_args()
    with args.ladder_log.open(encoding="utf-8") as handle:
        source_games = [g for g in map(json.loads, handle) if g["session_id"] in args.sessions]
    tags = {g["battle_tag"] for g in source_games}
    if len(tags) != len(source_games) or {g["session_id"] for g in source_games} != set(
        args.sessions
    ):
        raise ValueError("Duplicate battle or missing session in ladder log")
    header, rows = read_run(args.journal)
    rows = {k: r for k, r in rows.items() if k[0] in tags}
    games, files = [], {}
    for game in source_games:
        bundle = locate(game["state_replay_path"], args.ladder_dir, "state-replays")
        trace = locate(game["trace_path"], args.ladder_dir, "traces")
        if game["checkpoint_sha256"] != header["checkpoint_sha256"]:
            raise ValueError(f"Mixed checkpoints around {game['battle_tag']}")
        games.append(game_record(game, read_json(bundle), read_json(trace), rows))
        files[game["battle_tag"]] = {"state_replay": sha256(bundle), "trace": sha256(trace)}
    if rows:
        raise ValueError(f"Unexpected extra audited decisions, first {next(iter(rows))}")
    summary = summarize(games)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(
        json.dumps(
            {
                "schema": "vgc-md-ladder-loss-analysis-v1",
                "source": {
                    "sessions": args.sessions,
                    "analyzer_sha256": sha256(Path(__file__)),
                    "ladder_log_sha256": sha256(args.ladder_log),
                    "journal_sha256": sha256(args.journal),
                    "audit_header": header,
                    "replay_and_trace_sha256": files,
                },
                "thresholds": {
                    "early_turns": EARLY_TURNS,
                    "value_drop": VALUE_DROP,
                    "score_gap": SCORE_GAP,
                },
                "summary": summary,
                "games": games,
            },
            indent=2,
        )
        + "\n",
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
