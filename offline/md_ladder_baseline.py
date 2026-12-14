"""Summarize recorded games, including repeated opponents and decision clock usage."""

from __future__ import annotations

import argparse
import json
import math
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from vgc.damage import to_id
from vgc.evaluation import clustered_interval


def results(games):
    counts = defaultdict(list)
    for game in games:
        counts[game["opponent"].casefold()].append(int(game["won"]))
    clusters = [(sum(x), len(x)) for x in counts.values()]
    wins = sum(x[0] for x in clusters)
    return dict(
        games=len(games),
        wins=wins,
        losses=sum(r["lost"] for r in games),
        distinct=len(counts),
        rate=wins / len(games) if games else None,
        equal_opponent_rate=statistics.mean(w / n for w, n in clusters) if counts else None,
        approximate_opponent_ci95=clustered_interval(clusters) if len(counts) > 1 else None,
    )


def observed_moves(bundle):
    """Score only directly observed uses by the original active slots, never latent orders."""
    side = "p2" if bundle["player_side"] == "p1" else "p1"
    for d in bundle["decisions"]:
        if d["phase"] != "move":
            continue
        active = d["state"]["opponent_side"]["active_species"]
        beliefs = {o["species"]["value"]: o for o in d["belief"]["opponent"]}
        seen = set()
        for m in bundle["messages"][d["observation_cutoff"] :]:
            if len(m) < 2:
                continue
            if m[1] in ("turn", "win", "tie", "upkeep"):
                break
            if len(m) < 3 or not m[2].startswith(side):
                continue
            if m[1] == "swap":
                seen.update((0, 1))
            if m[1] not in ("move", "switch", "drag", "replace", "cant"):
                continue
            slot = {"a": 0, "b": 1}.get(m[2][2:3])
            if slot is None:
                continue
            skip = slot in seen
            seen.add(slot)
            if m[1] != "move":
                continue
            move = to_id(m[3])
            if skip or any(f.startswith("[from]") for f in m[4:]):
                yield "excluded", move
                continue
            b = beliefs.get(active[slot])
            if not b:
                yield "unmatched_species", move
                continue
            if move in b["moves"]["known"]:
                yield "known", move
                continue
            sets = b["coherent_set_configurations"].get("possibilities", [])
            if any(move in s["moves"] for s in sets):
                yield "in_saved_set", move
            elif any(move == s["value"] for s in b["moves"]["estimated"].get("possibilities", [])):
                yield "estimate_only", move
            else:
                yield "absent", move


def report(games):
    if not games or len({g["battle_tag"] for g in games}) != len(games):
        raise ValueError("Empty selection or duplicate battles")
    coverage = defaultdict(Counter)
    misses = Counter()
    clocks = defaultdict(list)
    teams = defaultdict(list)
    own = Counter()
    missing = over = 0
    for g in games:
        bundle = json.loads(Path(g["state_replay_path"]).read_text())
        if bundle["battle_tag"] != g["battle_tag"]:
            raise ValueError("Wrong replay")
        for category, move in observed_moves(bundle):
            coverage["all"][category] += 1
            coverage["won" if g["won"] else "lost" if g["lost"] else "draw"][category] += 1
            if category == "absent":
                misses[move] += 1
        own[bundle["own_team_sha256"]] += 1
        roster = bundle["decisions"][0]["state"]["opponent_preview_species"]
        teams[tuple(sorted(roster))].append(g)
        for t in json.loads(Path(g["trace_path"]).read_text()):
            if t["battle_tag"] != g["battle_tag"]:
                raise ValueError("Wrong trace")
            clock = t["notes"].get("clock")
            if not clock:
                missing += 1
                continue
            ms = clock["elapsed_ms"]
            over += ms > 1000 * clock["budget_s"]
            clocks[clock["decision_kind"]].append(ms)
    return dict(
        overall=results(games),
        saved_beliefs=coverage,
        absent_moves=misses.most_common(),
        checkpoints=Counter(g["checkpoint_sha256"] for g in games),
        own_teams=own,
        displayed_ratings=[g["rating"] for g in games],
        by_minimum_rating={
            n: results([g for g in games if (g["opponent_rating"] or 0) >= n])
            for n in (1500, 1600, 1700)
        },
        fallbacks=sum(g["fallback_count"] for g in games),
        missing_clocks=missing,
        above_budget=over,
        timing_ms={
            k: dict(
                n=len(xs),
                median=statistics.median(xs),
                p95=sorted(xs)[math.ceil(0.95 * len(xs)) - 1],
                maximum=max(xs),
            )
            for k, xs in clocks.items()
        },
        distinct_rosters=len(teams),
        repeated_rosters={
            " ".join(team): results(rows) for team, rows in teams.items() if len(rows) > 1
        },
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--sessions", nargs="+", default=["20261209T195951Z", "20261210T003620Z"])
    args = parser.parse_args()
    rows = [json.loads(s) for s in Path("runs/ladder.jsonl").read_text().splitlines() if s.strip()]
    games = [g for g in rows if g.get("session_id") in args.sessions]
    if set(args.sessions) != {g["session_id"] for g in games}:
        parser.error("Session missing")
    print(json.dumps(report(games), indent=2))
