"""Audit distribution shift between saved V5 public ladder games and offline position trials.

Read-only on experimental evidence; no simulator, network, or model inference.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime
import hashlib
import json
from pathlib import Path
import re

import numpy as np

from vgc.damage import to_id
from vgc.data import canonical_species_id, load_species

LADDER = Path("runs/ladder-v5-search-ab/ladder.jsonl")
OFFLINE = Path("runs/v5_final_search")
OUT = Path("runs/v5_transfer_audit")
ARMS = ("original", "selective")
PANEL_SEEDS = range(91260000, 98260001, 1000000)
N_BOOTSTRAP = 20000


def base_species(name):
    species = canonical_species_id(to_id(name.split(",")[0]))
    return to_id(load_species().get(species, {}).get("baseSpecies", species))


def roster(names):
    return tuple(sorted(base_species(name) for name in names))


def packed_species(team):
    return [base_species(parts[1] or parts[0]) for parts in
            (mon.split("|") for mon in team.split("]"))]


def win_rate(rows):
    return float(np.mean([row["score"] for row in rows])) if rows else None


def summary(rows):
    result = {}
    for arm in ARMS:
        games = [r for r in rows if r["arm"] == arm]
        ratings = [r["opponent_rating"] for r in games if r["opponent_rating"] is not None]
        expected = [r["expected"] for r in games if r["expected"] is not None]
        result[arm] = {
            "games": len(games), "wins": sum(r["score"] for r in games),
            "rate": win_rate(games), "mean_opponent_rating": float(np.mean(ratings)) if ratings else None,
            "mean_expected": float(np.mean(expected)) if expected else None,
        }
    a, b = (result[arm] for arm in ARMS)
    result["gap"] = None if not a["games"] or not b["games"] else b["rate"] - a["rate"]
    if result["gap"] is not None and all(x["mean_expected"] is not None for x in (a, b)):
        result["rating_expected_gap"] = b["mean_expected"] - a["mean_expected"]
        result["rating_residual_gap"] = result["gap"] - result["rating_expected_gap"]
    return result


def ladder_rows():
    games = [json.loads(line) for line in LADDER.read_text().splitlines()]
    rows = []
    for i, game in enumerate(games):
        arm = ARMS[game["rust_search_settings"]["selective_blend"]]
        if arm != (ARMS[0], ARMS[1], ARMS[1], ARMS[0])[i // 5 % 4]:
            raise ValueError("Unexpected ABBA schedule")
        state = json.loads(Path(game["state_replay_path"]).read_text())
        if state["battle_tag"] != game["battle_tag"] or state["policy_config"]["rust_selective_blend"] != (arm == ARMS[1]):
            raise ValueError("Replay identity mismatch")
        side = state["player_side"]
        foe = "p2" if side == "p1" else "p1"
        previews = defaultdict(list)
        leads = defaultdict(dict)
        for message in state["messages"]:
            if len(message) < 2:
                continue
            kind = message[1]
            if kind == "poke":
                previews[message[2]].append(base_species(message[3]))
            if kind == "switch":
                slot = message[2].split(":")[0]
                if len(slot) == 3:
                    leads[slot[:2]].setdefault(slot[-1], base_species(message[3]))
            if kind == "turn":
                break
        if any(len(previews[s]) != 6 or len(leads[s]) != 2 for s in (side, foe)):
            raise ValueError(f"Incomplete public preview or lead: {game['battle_tag']}")
        own_species = packed_species(state["own_packed_team"])
        opponent_roster = tuple(sorted(previews[foe]))
        own_roster = tuple(sorted(own_species))
        if own_roster != tuple(sorted(previews[side])):
            raise ValueError("Own packed and public roster mismatch")
        own_lead = tuple(sorted(leads[side].values()))
        opponent_lead = tuple(sorted(leads[foe].values()))
        preview = state["decisions"][0]["chosen_order"]
        digits = re.fullmatch(r"/team (\d{4})", preview)
        if not digits:
            raise ValueError("Missing chosen team")
        own_bring = tuple(sorted(own_species[int(d) - 1] for d in digits[1]))
        if own_lead != tuple(sorted(own_species[int(d) - 1] for d in digits[1][:2])):
            raise ValueError("Preview lead differs from opening switches")
        rating, opponent_rating = game["rating"], game["opponent_rating"]
        expected = None if None in (rating, opponent_rating) else (
            1 / (1 + 10 ** ((opponent_rating - rating) / 400))
        )
        traces = json.loads(Path(game["trace_path"]).read_text())
        if any(t["battle_tag"] != game["battle_tag"] for t in traces):
            raise ValueError("Decision trace identity mismatch")
        first = next((t.get("notes", {}).get("rust_decision") for t in traces if t["turn"] == 1), None)
        move_traces = [{
            "turn": t["turn"], "kind": t["notes"].get("clock", {}).get("decision_kind"),
            "policy_override": t["notes"].get("rust_decision", {}).get("search_overrode_policy"),
            "blend": t["notes"].get("rust_decision", {}).get("selective_blend"),
        } for t in traces if t["turn"] > 0]
        score = .5 if game["won"] is None else float(game["won"])
        rows.append({
            "index": i, "cycle": i // 20, "block": i // 5, "arm": arm,
            "tag": game["battle_tag"], "timestamp": game["timestamp"],
            "opponent": to_id(game["opponent"]), "rating": rating, "opponent_rating": opponent_rating,
            "score": score, "expected": expected, "own_roster": own_roster,
            "roster": opponent_roster, "own_lead": own_lead, "opponent_lead": opponent_lead,
            "own_bring": own_bring, "own_overlap": sum(x in own_roster for x in opponent_roster),
            "turns": game["turns"], "first_search": first, "move_traces": move_traces,
        })
    if len(rows) != 200 or len({r["tag"] for r in rows}) != 200:
        raise ValueError("Incomplete or duplicated ladder evidence")
    return rows


def offline_rows(own_species):
    rows = []
    for seed in PANEL_SEEDS:
        for shard in range(4):
            results = json.loads((OFFLINE / str(seed) / str(shard) / "results.json").read_text())
            if len(results["rows"]) != 48:
                raise ValueError("Incomplete offline panel")
            for r in results["rows"]:
                searches = r["searches"]
                ref = searches["10x4"]
                challenger = searches["10xblend"]
                if challenger["elapsed_seconds"] > 10:
                    challenger = searches["10xfull"]
                a = ref["choice"] if ref["elapsed_seconds"] <= 10 else r["raw"]
                b = challenger["choice"] if challenger["elapsed_seconds"] <= 10 else r["raw"]
                scores = dict(zip(r["candidates"], np.mean(r["terminal"], axis=0), strict=True))
                if len(r["terminal"]) != 48:
                    raise ValueError("Incomplete offline terminal draws")
                preview = r["preview"][r["side"]].split()[1]
                own_lead = tuple(sorted(own_species[int(d) - 1] for d in preview[:2]))
                own_bring = tuple(sorted(own_species[int(d) - 1] for d in preview))
                rows.append({"seed": seed, "game_seed": r["game_seed"], "roster": tuple(r["roster"]),
                             "turn": r["realized_turn"], "own_lead": own_lead, "own_bring": own_bring,
                             "original": float(scores[a]), "selective": float(scores[b]),
                             "delta": float(scores[b] - scores[a]), "changed": a != b})
    if len(rows) != 1536 or len({r["game_seed"] for r in rows}) != 1536:
        raise ValueError("Wrong total offline trials")
    return rows


def group(rows, key):
    groups = defaultdict(list)
    for row in rows:
        groups[key(row)].append(row)
    return groups


def paired(rows, key):
    """Within-common-group rate difference, equal group weights and overlap weights."""
    matched = []
    groups = group(rows, key)
    for label, games in groups.items():
        stats = summary(games)
        if stats["gap"] is not None:
            matched.append((label, stats))
    if not matched:
        return {"common_groups": 0}
    differences = np.array([item[1]["gap"] for item in matched])
    weights = np.array([min(item[1][a]["games"] for a in ARMS) for item in matched])
    n = len(matched)
    rng = np.random.default_rng(702026)
    picks = rng.integers(n, size=(N_BOOTSTRAP, n))
    draws = differences[picks].mean(axis=1)
    return {
        "groups_total": len(groups), "common_groups": n,
        "games_common": {arm: sum(x[1][arm]["games"] for x in matched) for arm in ARMS},
        "equal_group_gap": float(np.mean(differences)),
        "overlap_weighted_gap": float(np.average(differences, weights=weights)),
        "cluster_ci95": np.quantile(draws, [.025, .975]).tolist(),
        "matched": [{"group": label, **s} for label, s in sorted(matched, key=lambda x: -sum(x[1][a]["games"] for a in ARMS))],
    }


def cluster_gap(rows, key):
    groups = group(rows, key)
    cells = np.zeros((len(groups), 2, 2))
    for cell, games in zip(cells, groups.values(), strict=True):
        for r in games:
            cell[ARMS.index(r["arm"])] += [r["score"], 1]
    rng = np.random.default_rng(702026)
    n = len(cells)
    counts = rng.multinomial(n, np.full(n, 1 / n), size=N_BOOTSTRAP)
    draws = (counts @ cells.reshape(n, 4)).reshape(-1, 2, 2)
    draws = draws[(draws[:, :, 1] > 0).all(axis=1)]
    rates = draws[:, :, 0] / draws[:, :, 1]
    return {"groups": n, "ci95": np.quantile(rates[:, 1] - rates[:, 0], [.025, .975]).tolist()}


def nearest_rosters(query, corpus):
    overlap = max(len(set(query) & set(other)) for other in corpus)
    return overlap, [other for other in corpus if len(set(query) & set(other)) == overlap]


def species_distribution(rows, key):
    counts = Counter(s for row in rows for s in row[key])
    return {name: count / len(rows) for name, count in counts.most_common()}


def summarize_offline(rows):
    return dict(n=len(rows), rosters=len({r["roster"] for r in rows}),
                original=float(np.mean([r["original"] for r in rows])),
                selective=float(np.mean([r["selective"] for r in rows])),
                delta=float(np.mean([r["delta"] for r in rows])),
                changed=sum(r["changed"] for r in rows))


def repeated(rows, key):
    groups = group(rows, key)
    return {"unique": len(groups), "repeated_groups": sum(len(g) > 1 for g in groups.values()),
            "games_in_repeated_groups": sum(len(g) for g in groups.values() if len(g) > 1),
            "max_repetitions": max(map(len, groups.values()))}


def common_breakdown(rows, key):
    groups = group(rows, key)
    shared = {k for k, games in groups.items() if len({r["arm"] for r in games}) == 2}
    return {"shared": summary([r for r in rows if key(r) in shared]),
            "unshared": summary([r for r in rows if key(r) not in shared])}


def decision_coverage(rows):
    results = {}
    for arm in ARMS:
        decisions = [d for row in rows if row["arm"] == arm for d in row["move_traces"]]
        def phase(d):
            if d["kind"] != "normal":
                return "other_request"
            if d["turn"] == 1:
                return "turn_1"
            if d["turn"] <= 5:
                return "turns_2_to_5"
            return "turn_6_plus"
        results[arm] = {k: {"n": len(g), "overrides": sum(d["policy_override"] is True for d in g),
                            "blend_applied": sum(bool(d["blend"] and d["blend"]["applied"]) for d in g)}
                        for k, g in group(decisions, phase).items()}
    return results


def strata(rows, key):
    """Disjoint bins: each bin contributes its raw net-wins difference / 100 games."""
    output = []
    for label, games in sorted(group(rows, key).items()):
        result = summary(games)
        a, b = (result[arm] for arm in ARMS)
        output.append({"group": label, **result, "net_win_difference": b["wins"] - a["wins"]})
    return output


def audit():
    ladder = ladder_rows()
    own_species = packed_species(json.loads(Path(json.loads(LADDER.read_text().splitlines()[0])["state_replay_path"]).read_text())["own_packed_team"])
    off = offline_rows(own_species)
    by_roster = group(off, lambda r: r["roster"])
    terminal = summarize_offline(off)
    reference = json.loads((OFFLINE / "summary.json").read_text())["10"]["10xblend"]["diff"]["gain"]
    if not np.isclose(terminal["delta"], reference, atol=1e-12):
        raise ValueError(f"Offline gain mismatch: {terminal}")
    ladder_rosters = set(r["roster"] for r in ladder)
    for r in ladder:
        overlap, nearest = nearest_rosters(r["roster"], by_roster)
        r["offline_overlap"] = overlap
        r["nearest_offline_delta"] = float(np.mean([
            np.mean([x["delta"] for x in by_roster[team]]) for team in nearest
        ]))
    paired_keys = {"opponent": lambda r: r["opponent"], "roster": lambda r: r["roster"],
                   "opponent_roster": lambda r: (r["opponent"], r["roster"]),
                   "own_lead": lambda r: r["own_lead"],
                   "opponent_lead": lambda r: r["opponent_lead"], "cycle": lambda r: r["cycle"]}
    ladder_species = species_distribution(ladder, "roster")
    off_species = species_distribution(off, "roster")
    common_species = sorted(set(ladder_species) | set(off_species))
    species = []
    for s in common_species:
        games = [r for r in ladder if s in r["roster"]]
        stat = summary(games)
        offline_games = [r for r in off if s in r["roster"]]
        if min(stat[a]["games"] for a in ARMS) >= 5:
            species.append({"species": s, **stat, "offline_count": len(offline_games),
                            "offline_delta": summarize_offline(offline_games)["delta"] if offline_games else None})
    roster_matchups = [{"roster": team, **summary(games)} for team, games in group(ladder, lambda r:r["roster"]).items()]
    top_rosters = {tuple(x["roster"]) for x in sorted(roster_matchups, key=lambda r: -sum(r[a]["games"] for a in ARMS))[:3]}
    main_opponent = Counter(r["opponent"] for r in ladder).most_common(1)[0][0]
    report = {
        "overall": summary(ladder), "offline": terminal,
        "games_exact_offline_roster": sum(r["offline_overlap"] == 6 for r in ladder),
        "distinct_rosters_exact_overlap": len(ladder_rosters & set(by_roster)),
        "offline_rosters_total": len(by_roster), "ladder_rosters_total": len(ladder_rosters),
        "offline_positions_on_exact_ladder_roster": sum(r["roster"] in ladder_rosters for r in off),
        "offline_exact_ladder_rosters": summarize_offline([r for r in off if r["roster"] in ladder_rosters]) if ladder_rosters & set(by_roster) else None,
        "offline_nearest_portrait": {arm: float(np.mean([r["nearest_offline_delta"] for r in ladder if r["arm"] == arm])) for arm in ARMS},
        "repeated": {k: repeated(ladder, key) for k, key in paired_keys.items() if k in ("opponent","roster","opponent_roster")},
        "matched": {k: paired(ladder, key) for k, key in paired_keys.items()},
        "shared_and_unshared": {k: common_breakdown(ladder, key) for k, key in paired_keys.items() if k in ("opponent", "roster", "opponent_roster")},
        "sensitivity": {"most_common_opponent": main_opponent,
                        "excluding_most_common_opponent": summary([r for r in ladder if r["opponent"] != main_opponent]),
                        "three_most_common_rosters": summary([r for r in ladder if r["roster"] in top_rosters]),
                        "excluding_three_most_common_rosters": summary([r for r in ladder if r["roster"] not in top_rosters])},
        "cluster_uncertainty": {k: cluster_gap(ladder, key) for k, key in paired_keys.items() if k in ("opponent", "roster", "cycle")},
        "strata": {"offline_overlap": strata(ladder, lambda r: r["offline_overlap"]),
                   "own_overlap": strata(ladder, lambda r: r["own_overlap"]),
                   "opponent_rating": strata(ladder, lambda r: int(r["opponent_rating"] // 100 * 100)),
                   "rating_difference": strata(ladder, lambda r: int((r["opponent_rating"]-r["rating"]) // 100 * 100)),
                   "cycle": strata(ladder, lambda r: r["cycle"]),
                   "own_lead": strata(ladder, lambda r: r["own_lead"]),
                   "own_bring": strata(ladder, lambda r: r["own_bring"])},
        "offline_own_lead": [{"lead": key, **summarize_offline(g)} for key, g in group(off, lambda r:r["own_lead"]).items()],
        "offline_turn": [{"turn": key, **summarize_offline(g)} for key, g in group(off, lambda r:r["turn"]).items()],
        "species_matchups": sorted(species, key=lambda r: r["gap"]),
        "roster_matchups": sorted(roster_matchups, key=lambda r: -sum(r[a]["games"] for a in ARMS)),
        "species_prevalence": sorted([{"species": s, "ladder": ladder_species.get(s, 0.), "offline": off_species.get(s, 0.)}
                                      for s in common_species], key=lambda r: -abs(r["ladder"] - r["offline"])),
        "time_range": [ladder[0]["timestamp"], ladder[-1]["timestamp"]],
        "cycle_times": [{"cycle": cycle, "start": g[0]["timestamp"], "end": g[-1]["timestamp"],
                         "elapsed_min": (datetime.fromisoformat(g[-1]["timestamp"]) - datetime.fromisoformat(g[0]["timestamp"])).total_seconds() / 60}
                        for cycle, g in group(ladder, lambda r:r["cycle"]).items()],
        "first_turn_coverage": {arm: sum(r["first_search"] is not None for r in ladder if r["arm"] == arm)
                                for arm in ARMS},
        "decision_coverage": decision_coverage(ladder),
        "inputs": {"ladder_sha256": hashlib.sha256(LADDER.read_bytes()).hexdigest()},
    }
    OUT.mkdir(parents=True, exist_ok=True)
    for path, data in ((OUT / "summary.json", report), (OUT / "games.json", ladder)):
        path.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    print(json.dumps({k: report[k] for k in ("overall", "offline", "games_exact_offline_roster",
                    "distinct_rosters_exact_overlap", "repeated", "cluster_uncertainty",
                    "offline_nearest_portrait")}, indent=2))


if __name__ == "__main__":
    audit()
