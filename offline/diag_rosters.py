"""Rebuild frequently met ranked opponents with the openings those opponents really used.

Each roster is built only from the earlier half of its games. The later half is kept for
checking (offline.diag_preview). Reads saved public protocol; writes runs/diagnosis_v1/rosters.json.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from functools import lru_cache
import json
from pathlib import Path

import numpy as np

from offline import v5_coverage_pool as pool
from selfplay.v5_teacher import digest, json_digest, save_json
from tools.v5_meta import showdown_legality

OUT = Path("runs/diagnosis_v1")
LOGS = {
    "runs/ladder-v5c-ab/ladder.jsonl": 300,
    "runs/ladder-v5-ablation/ladder.jsonl": 270,
    "runs/ladder-v5-search-ab/ladder.jsonl": 200,
    "runs/ladder-v5-coverage/ladder.jsonl": 200,
    "runs/ladder-v5-calibration/ladder.jsonl": 270,
    "runs/v5_calibration/synced/runs/ladder-v5-calibration/ladder.jsonl": 130,
}
MIN_GAMES = 10
VERSIONS = 5
WEAK_BELOW = 0.35


def _artifact(path):
    """The last calibration segment was recorded under the main checkout's path."""
    path = Path(path)
    if path.exists():
        return path
    moved = Path(str(path).replace("/runs/ladder-", "/runs/v5_calibration/synced/runs/ladder-", 1))
    if not moved.exists():
        raise FileNotFoundError(path)
    return moved


def battle_number(tag):
    return int(tag.split("-")[2])


def opening(messages, side):
    """Ordered lead (left slot, right slot), then every other species seen, in order."""
    lead, seen = {}, []
    started = False
    for m in messages:
        if len(m) > 1 and m[1] == "turn":
            started = True
        if len(m) > 3 and m[1] in ("switch", "drag") and m[2].startswith(side):
            species = pool.base_roster((pool.species_id(m[3]),))[0]
            if not started:
                lead.setdefault(m[2][2], species)
            if species not in seen:
                seen.append(species)
    if set(lead) != {"a", "b"}:
        return None
    pair = [lead["a"], lead["b"]]
    return pair + [s for s in seen if s not in pair][:2]


@lru_cache(1)
def load_games():
    games = []
    for path, expected in LOGS.items():
        rows = [json.loads(line) for line in Path(path).read_text().splitlines()]
        if len(rows) != expected:
            raise ValueError(f"Incomplete campaign {path}")
        for r in rows:
            state_path, trace_path = _artifact(r["state_replay_path"]), _artifact(r["trace_path"])
            state = json.loads(state_path.read_text())
            other = "p2" if state["player_side"] == "p1" else "p1"
            forms = tuple(
                sorted(
                    pool.species_id(m[3]) for m in state["messages"] if m[1:3] == ["poke", other]
                )
            )
            first = json.loads(trace_path.read_text())[0]
            if first["turn"] != 0 or not first["chosen_order"].startswith("/team "):
                raise ValueError(f"Missing recorded pick {r['battle_tag']}")
            games.append(
                dict(
                    tag=r["battle_tag"],
                    v5=r.get("policy_arch") == "v5",
                    policy=r["policy"],
                    won=bool(r["won"]),
                    account=r["opponent"],
                    forms=forms,
                    side=other,
                    messages=state["messages"],
                    pick=first["chosen_order"].split()[1],
                    opening=opening(state["messages"], other),
                    state_path=str(state_path),
                    trace_path=str(trace_path),
                    log=path,
                )
            )
    if len({g["tag"] for g in games}) != 1370 or len(games) != 1370:
        raise ValueError("Expected 1,370 unique ranked games")
    return sorted(games, key=lambda g: battle_number(g["tag"]))


def frequent():
    """V5 games by exact public roster, for rosters met at least MIN_GAMES times."""
    groups = defaultdict(list)
    for g in load_games():
        if g["v5"]:
            groups[g["forms"]].append(g)
    return {f: g for f, g in groups.items() if len(g) >= MIN_GAMES}


def complete_openings(games):
    """Real openings as four species. Unseen back members use the roster's usual partners."""
    known = [g["opening"] for g in games if g["opening"]]
    counts = Counter(s for o in known for s in o[2:])
    rosters = pool.base_roster(games[0]["forms"])
    result = []
    for o in known:
        lead = tuple(sorted(o[:2]))
        same = Counter(s for k in known if tuple(sorted(k[:2])) == lead for s in k[2:])
        fill = sorted((s for s in rosters if s not in o), key=lambda s: (-same[s], -counts[s], s))
        result.append((o + fill)[:4])
    return result


def sets_of(packed):
    """Battle-relevant sets, ignoring team order, move order and gender."""
    out = set()
    for member in packed.split("]"):
        f = member.split("|")
        out.add((pool.member_species(member), f[2], f[3], frozenset(f[4].split(",")), f[5], f[6]))
    return frozenset(out)


def distinct_versions(ranked, need):
    """Best first, then versions differing in as many complete sets as possible."""
    chosen = []
    remaining = list({sets_of(t): t for t in reversed(ranked)}.values())[::-1]
    while remaining and len(chosen) < need:
        if not chosen:
            pick = remaining[0]
        else:
            pick = max(
                remaining,
                key=lambda t: (
                    min(len(sets_of(t) - sets_of(c)) for c in chosen),
                    -remaining.index(t),
                ),
            )
        chosen.append(pick)
        remaining.remove(pick)
    return chosen


def supported(member, facts):
    """Keep only sets that agree with what was publicly revealed, and that hold an item."""
    fields = member.split("|")
    item, moves = pool.to_id(fields[2]), {pool.to_id(m) for m in fields[4].split(",")}
    if not item:
        return False
    items = facts["items"]
    if items and items[item] < 0.2 * max(items.values()):
        return False
    common = max(facts["moves"].values(), default=0)
    seen = [m for m, n in facts["moves"].most_common(4) if n >= 2 and n >= 0.5 * common]
    return moves.issuperset(seen)


def sampled_teams(options, count, seed):
    """Plausible alternatives: each member drawn from its best-supported distinct sets."""
    rng = np.random.default_rng(seed)
    ranked = {}
    for species, rows in options.items():
        unique = {}
        for member, score, _ in rows:
            unique.setdefault(sets_of(member), (member, score[0]))
        ranked[species] = list(unique.values())[:12]
    teams = []
    for _ in range(count * 20):
        members, items = [], set()
        for species in rng.permutation(sorted(ranked)):
            rows = [r for r in ranked[species] if pool.to_id(r[0].split("|")[2]) not in items]
            if not rows:
                break
            weight = np.array([(1 + score) / (1 + i) for i, (_, score) in enumerate(rows)])
            member = rows[rng.choice(len(rows), p=weight / weight.sum())][0]
            members.append(member)
            items.add(pool.to_id(member.split("|")[2]))
        else:
            team = "]".join(sorted(members, key=pool.member_species))
            if team not in teams and not pool.pikapro.validate(team, pool.FORMAT_ID):
                teams.append(team)
        if len(teams) == count:
            break
    return teams


def build():
    sources, _, _ = pool.source_teams()
    by_species, exact = defaultdict(list), defaultdict(list)
    for s in sources:
        exact[s.forms].append(s)
        for member in s.packed.split("]"):
            by_species[pool.member_species(member)].append((member, s))
    rows = []
    for forms, games in sorted(frequent().items(), key=lambda kv: (-len(kv[1]), kv[0])):
        early, late = games[: len(games) // 2], games[len(games) // 2 :]
        evidence = defaultdict(lambda: {"moves": Counter(), "items": Counter()})
        for g in early:
            for s, facts in pool.public_evidence(g["messages"], g["side"], forms).items():
                for name, values in facts.items():
                    evidence[s][name].update(values)
        ready = [row[1] for row in pool.candidates(forms, evidence, exact[forms], by_species)]
        options = pool.ranked_options(forms, evidence, by_species)
        loose = sampled_teams(options, 30, battle_number(games[0]["tag"]) + 1)
        for s in forms:
            kept = [row for row in options[s] if supported(row[0], evidence[s])]
            options[s] = kept or options[s]
        mixed = [team for _, team, _ in pool.recombine(forms, options)][:20]
        varied = sampled_teams(options, 60, battle_number(games[0]["tag"]))
        teams = list(dict.fromkeys(ready + mixed + varied + loose))
        misses = {
            t: sum(not supported(m, evidence[pool.member_species(m)]) for m in t.split("]"))
            for t in teams
        }
        verdicts = showdown_legality(teams)
        if verdicts is None:
            raise RuntimeError("Showdown validation did not run")
        legal = [t for t, ok in zip(teams, verdicts, strict=True) if ok]
        # Prefer teams in which every set agrees with the evidence; relax only if needed.
        for allowed in range(7):
            agreeing = [t for t in legal if misses[t] <= allowed]
            if len({sets_of(t) for t in agreeing}) >= VERSIONS:
                break
        versions = distinct_versions(agreeing, VERSIONS)
        if len(versions) != VERSIONS or any(pool.form_roster(v) != forms for v in versions):
            raise ValueError(f"Too few legal versions for {forms}: {len(versions)}")
        picks = Counter(g["pick"] for g in games)
        if len(picks) != 1:
            raise ValueError(f"The V5 pick varied against {forms}: {picks}")
        wins = sum(g["won"] for g in games)
        rows.append(
            dict(
                forms=list(forms),
                games=len(games),
                wins=wins,
                weak=wins / len(games) < WEAK_BELOW,
                late_games=len(late),
                late_wins=sum(g["won"] for g in late),
                accounts=len({g["account"] for g in games}),
                pick=next(iter(picks)),
                openings=complete_openings(early),
                late_openings=complete_openings(late),
                versions=versions,
                sets_against_evidence=[misses[v] for v in versions],
                evidence={
                    s: {k: dict(v) for k, v in facts.items()} for s, facts in evidence.items()
                },
            )
        )
        print(len(games), wins, len(legal), rows[-1]["sets_against_evidence"], forms, flush=True)
    result = dict(
        rosters=rows,
        logs={p: digest(p) for p in LOGS},
        source=digest(__file__),
        rosters_sha256=json_digest(rows),
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "rosters.json", result)
    print(len(rows), "rosters;", sum(r["weak"] for r in rows), "weak")


def load(name="rosters.json"):
    data = json.loads((OUT / name).read_text())
    if json_digest(data["rosters"]) != data["rosters_sha256"]:
        raise ValueError("Roster file changed")
    return data["rosters"]


if __name__ == "__main__":
    build()
