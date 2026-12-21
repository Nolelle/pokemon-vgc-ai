"""Reconstruct exact public preview rosters from 470 rated V5 games using public sets."""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
from pathlib import Path

import pikapro

from selfplay.v5_teacher import digest, json_digest, load_pools, save_json
from selfplay.v5_rollouts import roster
from tools.build_ladder_team_pool import archetype_tag, fill_spreads
from tools.v5_meta import showdown_legality
from vgc.config import FORMAT_ID
from vgc.damage import to_id
from vgc.data import canonical_species_id, load_items, load_learnsets, load_moves, load_species
from vgc.sets import load_set_priors, load_usage_spreads, opponent_spread_hypotheses
from vgc.stats import STAT_IDS

OUT = Path("runs/v5_coverage_pool")
CAMPAIGNS = {
    Path("runs/ladder-v5-search-ab/ladder.jsonl"): 200,
    Path("runs/ladder-v5-ablation/ladder.jsonl"): 270,
}
REPLAYS = Path("data/replays") / FORMAT_ID


def species_id(name):
    return canonical_species_id(to_id(name.split(",")[0]))


def member_species(member):
    fields = member.split("|")
    return species_id(fields[1] or fields[0])


def form_roster(packed):
    return tuple(sorted(member_species(m) for m in packed.split("]")))


def base_roster(forms):
    data = load_species()
    return tuple(sorted(to_id(data[s].get("baseSpecies", s)) for s in forms))


def public_evidence(messages, side, forms):
    """Read executed moves and explicitly revealed items, one count per game."""
    active = {}
    seen = defaultdict(lambda: {"moves": set(), "items": set()})
    base_to_form = {base_roster((s,))[0]: s for s in forms}
    transformed = set()
    for msg in messages:
        if len(msg) < 4 or not msg[2].startswith(side):
            continue
        kind, who = msg[1:3]
        slot = who.split(":", 1)[0]
        if kind in ("switch", "drag", "replace"):
            s = species_id(msg[3])
            if s in load_species():
                active[slot] = base_to_form.get(base_roster((s,))[0])
            transformed.discard(slot)
        elif kind == "-transform":
            transformed.add(slot)
        elif active.get(slot) and slot not in transformed:
            mon = active[slot]
            if kind == "move" and not any(part.startswith("[from]") for part in msg[4:]):
                move = to_id(msg[3])
                if move in load_learnsets().get(mon, {}):
                    seen[mon]["moves"].add(move)
            elif kind == "-mega" and len(msg) > 4:
                item = to_id(msg[4])
                if item in load_items():
                    seen[mon]["items"].add(item)
            elif kind in ("-item", "-enditem") and not any(
                "Trick" in part or "Switcheroo" in part or "Symbiosis" in part for part in msg[4:]
            ):
                item = to_id(msg[3])
                if item in load_items():
                    seen[mon]["items"].add(item)
    return seen


def rated_rosters():
    counts = Counter()
    evidence = defaultdict(lambda: defaultdict(lambda: {"moves": Counter(), "items": Counter()}))
    tags = set()
    inputs = {}
    for path, expected in CAMPAIGNS.items():
        games = list(map(json.loads, path.read_text().splitlines()))
        if len(games) != expected:
            raise ValueError(f"Incomplete rated campaign {path}")
        inputs[str(path)] = digest(path)
        for game in games:
            replay_path = Path(game["state_replay_path"])
            state = json.loads(replay_path.read_text())
            tag = game["battle_tag"]
            if tag != state["battle_tag"] or tag in tags or game["format"] != FORMAT_ID:
                raise ValueError("Duplicate or mismatched battle record")
            tags.add(tag)
            other = "p2" if state["player_side"] == "p1" else "p1"
            forms = tuple(
                sorted(species_id(m[3]) for m in state["messages"] if m[1:3] == ["poke", other])
            )
            if len(forms) != 6 or len(set(forms)) != 6 or len(set(base_roster(forms))) != 6:
                raise ValueError(f"Invalid public preview {tag}: {forms}")
            counts[forms] += 1
            for species, facts in public_evidence(state["messages"], other, forms).items():
                for name, values in facts.items():
                    evidence[forms][species][name].update(values)
            inputs[str(replay_path)] = digest(replay_path)
    return counts, evidence, inputs


@dataclass(frozen=True)
class SourceTeam:
    packed: str
    source: str
    forms: tuple[str, ...]
    priority: int


def source_teams():
    """Complete legal-looking sets from local public sheets and prior public-derived pools."""
    sources = {}
    spreads = load_usage_spreads()
    for path in sorted(REPLAYS.glob("*.json")):
        replay = json.loads(path.read_text())
        if replay.get("formatid") != FORMAT_ID or "|showteam|" not in replay.get("log", ""):
            continue
        for line in replay["log"].splitlines():
            if not line.startswith("|showteam|"):
                continue
            _, _, side, sheet = line.split("|", 3)
            try:
                packed = fill_spreads(sheet, spreads, default=False)
                forms = form_roster(packed)
                if len(forms) != 6 or any(s not in load_species() for s in forms):
                    continue
            except (KeyError, IndexError, ValueError):
                continue
            sources.setdefault(packed, SourceTeam(packed, f"{path.name}:{side}", forms, 2))
    training, _ = load_pools()
    for i, (packed, _) in enumerate(training):
        sources.setdefault(
            packed, SourceTeam(packed, f"frozen-training-set:{i}", form_roster(packed), 1)
        )
    for directory in sorted(Path("data/selfplay").glob("md_ots_pool*")):
        for path in sorted(directory.glob("*.packed.txt")):
            packed = path.read_text().strip()
            sources.setdefault(packed, SourceTeam(packed, str(path), form_roster(packed), 2))
    return (
        list(sources.values()),
        {roster(packed) for packed, _ in training},
        {packed for packed, _ in training},
    )


def evidence_score(member, facts):
    fields = member.split("|")
    moves = {to_id(m) for m in fields[4].split(",")}
    item = to_id(fields[2])
    return sum(facts["moves"][m] for m in moves) + 2 * facts["items"][item]


def prior_members(species, facts):
    """Build missing complete sets by completing public joint set priors with legal moves."""
    record = load_set_priors().get("species", {}).get(species, {})
    species_data = load_species()[species]
    legal_moves = load_learnsets().get(species, {})
    legal_items = load_items()
    abilities = {to_id(s) for s in species_data["abilities"].values()}
    move_stats = Counter(record.get("moves", {})) + facts["moves"]
    if not move_stats:
        move_stats = Counter({m: 1 for m in legal_moves})
    # Prefer popular legal moves, then generic STAB and power when no prior is available.
    ranked_moves = sorted(
        legal_moves,
        key=lambda m: (
            -move_stats[m],
            m != "protect",
            load_moves().get(m, {}).get("type") not in species_data.get("types", []),
            -int(load_moves().get(m, {}).get("basePower") or 0),
            m,
        ),
    )
    item_stats = Counter(record.get("items", {})) + facts["items"]
    # Generic item frequencies are a fallback only for a species without public item evidence.
    if not item_stats:
        for entry in load_set_priors().get("species", {}).values():
            item_stats.update(entry.get("items", {}))

    def legal_item(item):
        entry = legal_items.get(item, {})
        return entry and (
            not entry.get("megaStone") or species in {to_id(s) for s in entry.get("itemUser", [])}
        )

    items = [i for i, _ in item_stats.most_common() if legal_item(i)][:10] + [""]
    required = species_data.get("requiredItem")
    if required:
        items = [to_id(required)]
    ability_stats = Counter(record.get("abilities", {}))
    ordered_abilities = sorted(abilities, key=lambda a: (-ability_stats[a], a))
    spread_options = opponent_spread_hypotheses(species, limit=2)
    configurations = sorted(record.get("configurations", []), key=lambda c: -c["count"])[:8]
    for item in items:
        matching = [c for c in configurations if c.get("item") == item] or configurations[:2]
        for config in [*matching[:2], {}]:
            observed = [m for m, _ in facts["moves"].most_common() if m in legal_moves]
            moves = list(
                dict.fromkeys(
                    [
                        *observed,
                        *[m for m in config.get("moves", []) if m in legal_moves],
                        *ranked_moves,
                    ]
                )
            )[:4]
            ability = config.get("ability")
            if ability not in abilities:
                ability = ordered_abilities[0]
            for spread, nature, _ in spread_options:
                stat = ",".join(str(spread.get(s, 0) or "") for s in STAT_IDS)
                name = species_data["name"]
                yield f"{name}||{item}|{ability}|{','.join(moves)}|{nature}|{stat}||||50|"


def ranked_options(forms, evidence, by_species):
    """Score complete public sets by observed facts and overlap of their source roster."""
    options = {}
    target = set(forms)
    for s in forms:
        facts = evidence[s]
        variants = {}
        for member, source in by_species.get(s, []):
            score = (
                evidence_score(member, facts),
                len(target.intersection(source.forms)),
                source.priority,
            )
            old = variants.get(member)
            if old is None or score > old[0]:
                variants[member] = (score, source.source)
        # Permit synthesized alternatives for uncovered forms and item-clause conflicts.
        for member in prior_members(s, facts):
            variants.setdefault(member, ((evidence_score(member, facts), 0, 0), "public-set-prior"))
        ranked = sorted(variants.items(), key=lambda v: (v[1][0], v[0]), reverse=True)
        # Keep diverse item choices, including a few variants for each item.
        by_item = Counter()
        kept = []
        for member, (score, source) in ranked:
            item = to_id(member.split("|")[2])
            if by_item[item] >= 4:
                continue
            by_item[item] += 1
            kept.append((member, score, source))
            if len(kept) >= 60:
                break
        options[s] = kept
    return options


def recombine(forms, options):
    """Beam search for combinations of complete sets that satisfy the unique-item clause."""
    states = [((0, 0, 0), frozenset(), [], [])]
    for s in sorted(forms, key=lambda species: len(options[species])):
        expanded = []
        for score, used, members, sources in states:
            for member, quality, source in options[s]:
                item = to_id(member.split("|")[2])
                if item and item in used:
                    continue
                expanded.append(
                    (
                        tuple(a + b for a, b in zip(score, quality, strict=True)),
                        used | ({item} if item else set()),
                        [*members, member],
                        [*sources, source],
                    )
                )
        expanded.sort(key=lambda t: t[0], reverse=True)
        states = expanded[:80]
        if not states:
            break
    for score, _, members, sources in states:
        # Canonical ordering avoids correlation of arbitrary input order and preview.
        team = "]".join(sorted(members, key=member_species))
        if not pikapro.validate(team, FORMAT_ID):
            yield score, team, sources


def candidates(forms, evidence, exact, by_species):
    result = []
    for source in exact:
        team = source.packed
        score = sum(
            evidence_score(member, evidence[member_species(member)]) for member in team.split("]")
        )
        if not pikapro.validate(team, FORMAT_ID):
            result.append(
                ((score, 36, source.priority * 6), team, [source.source] * 6, "exact_public_team")
            )
    result.sort(key=lambda row: row[0], reverse=True)
    result = result[:4]
    if not result:
        options = ranked_options(forms, evidence, by_species)
        result += [
            (score, team, sources, "recombined")
            for score, team, sources in recombine(forms, options)
        ][:6]
    return result


def build(out=OUT):
    counts, evidence, inputs = rated_rosters()
    sources, train_rosters, train_teams = source_teams()
    by_species = defaultdict(list)
    exact = defaultdict(list)
    for source in sources:
        exact[source.forms].append(source)
        for member in source.packed.split("]"):
            by_species[member_species(member)].append((member, source))
    forms_list = sorted(counts, key=lambda r: (-counts[r], r))
    alternatives = {
        forms: candidates(forms, evidence[forms], exact[forms], by_species) for forms in forms_list
    }
    teams = list(dict.fromkeys(t for rows in alternatives.values() for _, t, _, _ in rows))
    verdicts = showdown_legality(teams)
    if verdicts is None:
        raise RuntimeError("Could not validate reconstructed teams with the pinned Showdown engine")
    valid = {team for team, legal in zip(teams, verdicts, strict=True) if legal}
    manifest = []
    for forms in forms_list:
        choices = [row for row in alternatives[forms] if row[1] in valid]
        if not choices and exact[forms]:
            options = ranked_options(forms, evidence[forms], by_species)
            extra = [(score, t, src, "recombined") for score, t, src in recombine(forms, options)][
                :12
            ]
            verdicts = showdown_legality([r[1] for r in extra])
            if verdicts is None:
                raise RuntimeError("Showdown validation failed on retry")
            choices = [r for r, v in zip(extra, verdicts, strict=True) if v]
        if not choices:
            print("unreconstructed", counts[forms], forms, flush=True)
            continue
        _, team, lineage, source = choices[0]
        if form_roster(team) != forms:
            raise ValueError("Reconstruction changed the public preview")
        base = base_roster(forms)
        manifest.append(
            dict(
                roster=list(forms),
                base_roster=list(base),
                frequency=counts[forms],
                training_roster=base in train_rosters,
                exact_training_team=team in train_teams,
                source=source,
                lineage=lineage,
                archetype=archetype_tag(team),
                packed=team,
                evidence={s: {k: dict(v) for k, v in evidence[forms][s].items()} for s in forms},
                covered_moves=sum(
                    evidence_score(
                        member,
                        {
                            "moves": evidence[forms][member_species(member)]["moves"],
                            "items": Counter(),
                        },
                    )
                    for member in team.split("]")
                ),
                observed_moves=sum(sum(ev["moves"].values()) for ev in evidence[forms].values()),
            )
        )
    if len(manifest) != len(counts):
        raise ValueError(f"Unreconstructed roster(s): {len(counts) - len(manifest)}")
    out.mkdir(parents=True, exist_ok=True)
    report = dict(
        input_games=sum(counts.values()),
        roster_count=len(manifest),
        base_roster_count=len({tuple(r["base_roster"]) for r in manifest}),
        training_rosters=sum(r["training_roster"] for r in manifest),
        training_games=sum(r["frequency"] for r in manifest if r["training_roster"]),
        exact_training_teams=sum(r["exact_training_team"] for r in manifest),
        source_rosters=dict(Counter(r["source"] for r in manifest)),
        source_games=dict(
            Counter(
                {
                    source: sum(r["frequency"] for r in manifest if r["source"] == source)
                    for source in {r["source"] for r in manifest}
                }
            )
        ),
        prior_composed_members=sum(
            src == "public-set-prior" for r in manifest for src in r["lineage"]
        ),
        covered_moves=sum(r["covered_moves"] for r in manifest),
        observed_moves=sum(r["observed_moves"] for r in manifest),
        archetype_games={
            style: sum(r["frequency"] for r in manifest if r["archetype"] == style)
            for style in sorted({r["archetype"] for r in manifest})
        },
        sources_sha256=json_digest(inputs),
        manifest_sha256=json_digest(manifest),
    )
    save_json(out / "rosters.json", manifest)
    save_json(out / "pool_report.json", report)
    save_json(out / "rated_sources.json", inputs)
    print(json.dumps(report, indent=2), flush=True)
    return manifest, report


def verify(out=OUT):
    rows = json.loads((out / "rosters.json").read_text())
    report = json.loads((out / "pool_report.json").read_text())
    counts, _, inputs = rated_rosters()
    if (
        json_digest(rows) != report["manifest_sha256"]
        or json_digest(inputs) != report["sources_sha256"]
        or {tuple(r["roster"]): r["frequency"] for r in rows} != dict(counts)
        or any(tuple(r["roster"]) != form_roster(r["packed"]) for r in rows)
        or any(pikapro.validate(r["packed"], FORMAT_ID) for r in rows)
        or showdown_legality([r["packed"] for r in rows]) != [True] * len(rows)
    ):
        raise ValueError("Pool identity, frequency, or legality differs")
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=OUT)
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    if args.verify:
        print(f"Verified {len(verify(args.out))} reconstructed rosters")
    else:
        build(args.out)


if __name__ == "__main__":
    main()
