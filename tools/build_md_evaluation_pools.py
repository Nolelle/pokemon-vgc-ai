#!/usr/bin/env python
"""Build or verify fixed Regulation M-D evaluation pools from local replay sheets.

Use replay-derived teams in the expanded pool where their rosters are new. Fill the
expanded and final pools with recombinations of complete sets from two same-style
replay sheets. The final pool measures generalization to new combinations. Both pools
use historical set information and inferred Stat Points, so neither is a future
ladder sample. The existing replay and training artifacts are read-only inputs.

    .venv/bin/python tools/build_md_evaluation_pools.py
    .venv/bin/python tools/build_md_evaluation_pools.py --verify
"""

from __future__ import annotations

import argparse
import hashlib
import json
import subprocess
from collections import Counter, defaultdict
from dataclasses import dataclass
from datetime import UTC, date, datetime
from itertools import combinations
from pathlib import Path
from random import Random
from typing import Any

import pikapro

from build_ladder_team_pool import DEFAULT_REPLAYS_DIR, fill_spreads
from vgc.archetypes import WEATHER_ABILITY_MAP, weather_mega_stone_map
from vgc.config import FORMAT_ID, REPO_ROOT, SHOWDOWN_REPO
from vgc.damage import to_id
from vgc.data import canonical_species_id, load_items, load_mechanics_catalog, load_species
from vgc.node import find_node, node_environment
from vgc.sets import load_usage_spreads

SELFPLAY = REPO_ROOT / "data/selfplay"
DEFAULT_OUT = SELFPLAY / "md_evaluation_20261211"
DEFAULT_THROUGH = date(2026, 12, 10)
CORPUS_RATING = 1200
POOL_NAMES = ("expanded", "final")
STYLE_QUOTA = {
    "other": 8,
    "tailwind": 11,
    "trickroom": 9,
    "sun": 8,
    "rain": 4,
    "sand": 4,
    "snow": 4,
}
Roster = tuple[str, ...]


def digest(data: bytes | str) -> str:
    return hashlib.sha256(data.encode() if isinstance(data, str) else data).hexdigest()


def read_json(path: Path) -> Any:
    return json.loads(path.read_text())


def write_json(path: Path, value: Any) -> None:
    path.write_text(json.dumps(value, indent=2, sort_keys=True) + "\n")


def base_species_roster(species: list[str]) -> Roster:
    return tuple(sorted(to_id(load_species().get(sp, {}).get("baseSpecies", sp)) for sp in species))


def species_and_roster(packed: str) -> tuple[list[str], Roster]:
    species = [
        canonical_species_id(to_id(p[1] or p[0]))
        for p in (member.split("|") for member in packed.split("]"))
    ]
    return species, base_species_roster(species)


def style(packed: str, mega_weathers: dict[str, str]) -> str:
    fields = [member.split("|") for member in packed.split("]")]
    weather = {
        tag
        for p in fields
        for tag in (WEATHER_ABILITY_MAP.get(to_id(p[3])), mega_weathers.get(to_id(p[2])))
        if tag
    }
    if weather:
        return "+".join(sorted(weather))
    moves = {to_id(m) for p in fields for m in p[4].split(",")}
    if "trickroom" in moves:
        return "trickroom"
    return "tailwind" if "tailwind" in moves else "other"


@dataclass(frozen=True)
class Sheet:
    packed: str
    player: str
    side: str
    replay_id: str
    rating: int
    uploadtime: int

    def source(self) -> dict[str, Any]:
        return {
            "replay_id": self.replay_id,
            "side": self.side,
            "rating": self.rating,
            "uploadtime": self.uploadtime,
            "sheet_sha256": digest(self.packed),
        }


def replay_sources(directory: Path, through: date) -> tuple[list[Sheet], set[Roster]]:
    sheets = []
    preview_rosters = set()
    for path in sorted(directory.glob(f"{FORMAT_ID}-*.json")):
        replay = read_json(path)
        uploaded = replay["uploadtime"]
        if datetime.fromtimestamp(uploaded, UTC).date() > through:
            continue
        rating = replay.get("rating") or 0
        lines = replay.get("log", "").splitlines()
        if replay.get("id") != path.stem or replay.get("formatid") != FORMAT_ID:
            raise ValueError(f"Replay identity or format mismatch: {path}")
        players = {}
        preview: dict[str, list[str]] = defaultdict(list)
        for line in lines:
            if line.startswith("|poke|"):
                _, _, side, details, *_ = line.split("|")
                preview[side].append(canonical_species_id(to_id(details.split(",")[0])))
            elif line.startswith("|player|"):
                _, _, side, player, *_ = line.split("|")
                if player:
                    players[side] = to_id(player)
            elif rating >= CORPUS_RATING and line.startswith("|showteam|"):
                _, _, side, packed = line.split("|", 3)
                if players.get(side) and len(packed.split("]")) == 6:
                    sheets.append(Sheet(packed, players[side], side, path.stem, rating, uploaded))
        preview_rosters.update(
            base_species_roster(members) for members in preview.values() if len(members) == 6
        )
    sheets.sort(key=lambda s: (-s.rating, -s.uploadtime, s.replay_id, s.side))
    return sheets, preview_rosters


def historical_inputs() -> tuple[set[Roster], set[str], dict[str, Any]]:
    """Exclude observed training, prior evaluation, and known ladder-team rosters."""
    training_names = (
        "v2_expanded_train_manifest.json",
        "v3_clean_train_manifest.json",
        "v3b_nov_meta_train_manifest.json",
        "v4_nov_meta_weighted_manifest.json",
        "v4d_regmd_weighted_manifest.json",
        "v4f_regmd_weighted_manifest.json",
        "v4f_sd2_regmd_weighted_manifest.json",
        "v4g_regmd_weighted_manifest.json",
    )
    training = {SELFPLAY / name for name in training_names}
    evaluation = {
        SELFPLAY / "md_holdout_manifest.json",
        SELFPLAY / "mc_sheet_pool_v2/manifest.json",
        *SELFPLAY.glob("*/holdout_manifest.json"),
        *SELFPLAY.glob("md_ots_pool*/manifest.json"),
    }
    settings = sorted((REPO_ROOT / "runs").glob("rust_v4*/settings.json"))
    for path in settings:
        record = read_json(path)
        if record.get("team_manifest"):
            training.add(REPO_ROOT / record["team_manifest"])
        if record.get("holdout_manifest"):
            evaluation.add(REPO_ROOT / record["holdout_manifest"])
    rosters: set[Roster] = set()
    replays: set[str] = set()
    inventories = {}
    for category, paths in (
        ("training_manifests", training),
        ("evaluation_and_sheet_manifests", evaluation),
    ):
        inventories[category] = {}
        for path in sorted(paths):
            rows = read_json(path)
            packed = []
            for row in rows:
                team = (path.parent / row["file"]).read_text().strip()
                packed.append(team)
                rosters.add(species_and_roster(team)[1])
                replay_id = (
                    row.get("replay_id")
                    or row.get("source", "").removeprefix("md_ots:").split(":")[0]
                )
                if replay_id.startswith(f"{FORMAT_ID}-"):
                    replays.add(replay_id)
            inventories[category][str(path.relative_to(REPO_ROOT))] = {
                "teams": len(rows),
                "manifest_sha256": digest(path.read_bytes()),
                "packed_contents_sha256": digest("\n".join(packed)),
            }
    ladder_teams = sorted((REPO_ROOT / "teams").rglob("*.packed.txt"))
    rosters.update(species_and_roster(path.read_text().strip())[1] for path in ladder_teams)
    inventories["run_settings"] = {
        str(path.relative_to(REPO_ROOT)): digest(path.read_bytes()) for path in settings
    }
    inventories["ladder_teams"] = {
        str(path.relative_to(REPO_ROOT)): digest(path.read_bytes()) for path in ladder_teams
    }
    return rosters, replays, inventories


def five_species(roster: Roster) -> set[Roster]:
    return set(combinations(roster, 5))


def legality_errors(packed: str, node: str) -> list[str]:
    errors = list(pikapro.validate(packed, FORMAT_ID) or [])
    result = subprocess.run(
        [node, "pokemon-showdown", "validate-team", FORMAT_ID],
        cwd=SHOWDOWN_REPO,
        input=packed,
        capture_output=True,
        text=True,
        env=node_environment(node),
        timeout=30,
    )
    if result.returncode:
        errors.append(
            (result.stdout + result.stderr).strip() or f"Showdown exit {result.returncode}"
        )
    return errors


def showteam_record(packed: str, sheet: Sheet, archetype: str) -> dict[str, Any]:
    return {
        "archetype": archetype,
        "source": "replay_sheet_inferred_stat_points",
        "lineage": [sheet.source()],
        "packed": packed,
    }


def select_observed(
    sheets: list[Sheet],
    blocked_rosters: set[Roster],
    blocked_replays: set[str],
    blocked_fives: set[Roster],
    mega_weathers: dict[str, str],
    node: str,
) -> tuple[list[dict[str, Any]], Counter[str]]:
    records = []
    used_players: set[str] = set()
    used_replays: set[str] = set()
    used_fives: set[Roster] = set()
    counts: Counter[str] = Counter()
    for sheet in sheets:
        roster = species_and_roster(sheet.packed)[1]
        fives = five_species(roster)
        if sheet.replay_id in blocked_replays or roster in blocked_rosters or len(set(roster)) != 6:
            counts["historical_roster_or_replay"] += 1
            continue
        if fives & blocked_fives:
            counts["five_species_of_historical_team"] += 1
            continue
        if sheet.player in used_players or sheet.replay_id in used_replays or fives & used_fives:
            counts["near_duplicate_of_selected_sheet"] += 1
            continue
        packed = fill_spreads(sheet.packed, load_usage_spreads(), default=True)
        if legality_errors(packed, node):
            counts["failed_legality"] += 1
            continue
        records.append(showteam_record(packed, sheet, style(packed, mega_weathers)))
        used_players.add(sheet.player)
        used_replays.add(sheet.replay_id)
        used_fives.update(fives)
        counts["selected"] += 1
    return records, counts


def anchor_teams(
    sheets: list[Sheet], mega_weathers: dict[str, str], seed: int
) -> dict[str, dict[str, list[tuple[Sheet, list[str]]]]]:
    """Assign each player to just one source bank, stratified by their best-rated sheet."""
    by_style: dict[str, dict[str, tuple[Sheet, list[str]]]] = defaultdict(dict)
    used_players: set[str] = set()
    seen_rosters: set[Roster] = set()
    for sheet in sheets:
        roster = species_and_roster(sheet.packed)[1]
        if sheet.player in used_players or roster in seen_rosters or len(set(roster)) != 6:
            continue
        packed = fill_spreads(sheet.packed, load_usage_spreads(), default=True)
        if pikapro.validate(packed, FORMAT_ID):
            continue
        by_style[style(packed, mega_weathers)][sheet.player] = (sheet, packed.split("]"))
        used_players.add(sheet.player)
        seen_rosters.add(roster)
    rng = Random(seed)
    banks: dict[str, dict[str, list[tuple[Sheet, list[str]]]]] = {name: {} for name in POOL_NAMES}
    for archetype, unique in sorted(by_style.items()):
        anchors = list(unique.values())
        rng.shuffle(anchors)
        middle = (len(anchors) + 1) // 2
        banks["expanded"][archetype] = anchors[:middle]
        banks["final"][archetype] = anchors[middle:]
    return banks


def add_recombinations(
    records: list[dict[str, Any]],
    banks: dict[str, list[tuple[Sheet, list[str]]]],
    reserved_fives: set[Roster],
    preview_rosters: set[Roster],
    mega_weathers: dict[str, str],
    node: str,
    seed: int,
) -> dict[str, int]:
    rng = Random(seed)
    counts: Counter[str] = Counter(row["archetype"] for row in records)
    mega_items = {item for item, data in load_items().items() if data.get("megaStone")}
    for archetype, target in STYLE_QUOTA.items():
        anchors = banks.get(archetype, [])
        if len(anchors) < 2:
            continue
        for _ in range(5000):
            if counts[archetype] >= target:
                break
            (left, first), (right, second) = rng.sample(anchors, 2)
            left_count = rng.choice((2, 3, 4))
            members = rng.sample(first, left_count) + rng.sample(second, 6 - left_count)
            rng.shuffle(members)
            packed = "]".join(members)
            roster = species_and_roster(packed)[1]
            items = [to_id(member.split("|")[2]) for member in members]
            held_items = [item for item in items if item]
            fives = five_species(roster)
            if (
                len(set(roster)) != 6
                or len(held_items) != len(set(held_items))
                or not (set(held_items) & mega_items)
                or fives & reserved_fives
                or roster in preview_rosters
                or style(packed, mega_weathers) != archetype
                or legality_errors(packed, node)
            ):
                continue
            records.append(
                {
                    "archetype": archetype,
                    "source": "recombined_replay_sheet_sets",
                    "lineage": [left.source(), right.source()],
                    "packed": packed,
                }
            )
            reserved_fives.update(fives)
            counts[archetype] += 1
    return {key: max(0, target - counts[key]) for key, target in STYLE_QUOTA.items()}


def write_pool(out: Path, name: str, records: list[dict[str, Any]]) -> None:
    path = out / name
    path.mkdir(parents=True)
    rows = []
    for index, record in enumerate(records):
        packed = record["packed"]
        species, roster = species_and_roster(packed)
        team_id = f"md-{name}-{index + 1:03d}"
        filename = f"{name}/{team_id}.packed.txt"
        (out / filename).write_text(packed + "\n")
        rows.append(
            {
                **{key: value for key, value in record.items() if key != "packed"},
                "file": filename,
                "team_id": team_id,
                "species": species,
                "base_species_roster": roster,
                "packed_sha256": digest(packed),
            }
        )
    write_json(out / f"{name}_manifest.json", rows)


def verify_pools(
    out: Path,
    historical_rosters: set[Roster],
    blocked_replays: set[str],
    sheets: list[Sheet],
    preview_rosters: set[Roster],
    node: str,
    *,
    revalidate: bool,
) -> dict[str, Any]:
    audits = {}
    historical_fives = {five for roster in historical_rosters for five in five_species(roster)}
    preview_fives = {five for roster in preview_rosters for five in five_species(roster)}
    sheets_by_source = {
        (sheet.replay_id, sheet.side, digest(sheet.packed)): sheet for sheet in sheets
    }
    mega_weathers = weather_mega_stone_map()
    used_fives: set[Roster] = set()
    for name in POOL_NAMES:
        manifest = out / f"{name}_manifest.json"
        rows = read_json(manifest)
        if len(rows) < 32:
            raise ValueError(f"{name} requires at least 32 teams, has {len(rows)}")
        ids = set()
        preview_overlap: dict[str, Counter[str]] = defaultdict(Counter)
        for row in rows:
            packed = (out / row["file"]).read_text().strip()
            species, roster = species_and_roster(packed)
            fives = five_species(roster)
            if (
                len(roster) != 6
                or len(set(roster)) != 6
                or list(roster) != row["base_species_roster"]
                or species != row["species"]
                or digest(packed) != row["packed_sha256"]
                or row["team_id"] in ids
                or roster in historical_rosters
                or fives & historical_fives
                or fives & used_fives
                or style(packed, mega_weathers) != row["archetype"]
            ):
                raise ValueError(f"Pool identity or lineup overlap failed: {row['file']}")
            parents = [
                sheets_by_source[(record["replay_id"], record["side"], record["sheet_sha256"])]
                for record in row["lineage"]
            ]
            if [parent.source() for parent in parents] != row["lineage"]:
                raise ValueError(f"Sheet lineage metadata differs for {row['file']}")
            filled_parents = [
                fill_spreads(parent.packed, load_usage_spreads(), default=True)
                for parent in parents
            ]
            source = row["source"]
            if source == "recombined_replay_sheet_sets":
                members = set(packed.split("]"))
                parent_members = [set(parent.split("]")) for parent in filled_parents]
                if (
                    len(parent_members) != 2
                    or roster in preview_rosters
                    or not members <= set.union(*parent_members)
                    or any(len(members & parent) < 2 for parent in parent_members)
                ):
                    raise ValueError(f"Invalid recombination: {row['file']}")
            elif (
                name != "expanded"
                or source != "replay_sheet_inferred_stat_points"
                or filled_parents != [packed]
                or parents[0].replay_id in blocked_replays
            ):
                raise ValueError(f"Invalid replay-sheet source: {row['file']}")
            if revalidate and (errors := legality_errors(packed, node)):
                raise ValueError(f"Illegal team {row['file']}: {errors}")
            ids.add(row["team_id"])
            used_fives.update(fives)
            preview_overlap[source]["six_species"] += roster in preview_rosters
            preview_overlap[source]["exactly_five_species"] += (
                bool(fives & preview_fives) and roster not in preview_rosters
            )
        audits[name] = {
            "teams": len(rows),
            "archetypes": dict(Counter(row["archetype"] for row in rows)),
            "sources": dict(Counter(row["source"] for row in rows)),
            "manifest_sha256": digest(manifest.read_bytes()),
            "teams_sharing_five_or_more_base_species_with_inventory_or_either_pool": 0,
            "teams_overlapping_archived_replay_previews": {
                k: dict(v) for k, v in preview_overlap.items()
            },
        }
    return audits


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--replays-dir", type=Path, default=DEFAULT_REPLAYS_DIR)
    parser.add_argument("--seed", type=int, default=20261211)
    parser.add_argument(
        "--through",
        type=date.fromisoformat,
        default=DEFAULT_THROUGH,
        help="Last included replay date in UTC",
    )
    parser.add_argument("--verify", action="store_true")
    args = parser.parse_args()
    node = find_node()
    showdown_commit = subprocess.check_output(
        ["git", "rev-parse", "HEAD"], cwd=SHOWDOWN_REPO, text=True
    ).strip()
    if showdown_commit != load_mechanics_catalog()["generated_from"]["showdown_commit"]:
        raise ValueError("Showdown checkout does not match the Champions mechanics catalog")
    historical_rosters, blocked_replays, inventories = historical_inputs()
    audit_path = args.out / "audit.json"
    if args.verify:
        recorded = read_json(audit_path)
        sheets, preview_rosters = replay_sources(
            args.replays_dir, date.fromisoformat(recorded["last_replay_date_utc"])
        )
        audits = verify_pools(
            args.out,
            historical_rosters,
            blocked_replays,
            sheets,
            preview_rosters,
            node,
            revalidate=True,
        )
        if audits != recorded["pools"]:
            raise ValueError("Frozen evaluation manifest differs from its recorded fingerprint")
        print(json.dumps(audits, sort_keys=True))
        return 0
    if args.out.exists():
        raise ValueError(
            f"Refusing to overwrite frozen output {args.out}. Use --verify or a new --out."
        )

    sheets, preview_rosters = replay_sources(args.replays_dir, args.through)
    blocked_fives = {five for roster in historical_rosters for five in five_species(roster)}
    mega_weathers = weather_mega_stone_map()
    observed, observed_counts = select_observed(
        sheets, historical_rosters, blocked_replays, blocked_fives, mega_weathers, node
    )
    reserved_fives = blocked_fives | {
        five
        for record in observed
        for five in five_species(species_and_roster(record["packed"])[1])
    }
    # Reserve the final pool first. No expanded results determine its composition.
    banks = anchor_teams(sheets, mega_weathers, args.seed)
    records: dict[str, list[dict[str, Any]]] = {"expanded": observed, "final": []}
    shortfalls = {}
    for offset, name in enumerate(reversed(POOL_NAMES), 1):
        shortfalls[name] = add_recombinations(
            records[name],
            banks[name],
            reserved_fives,
            preview_rosters,
            mega_weathers,
            node,
            args.seed + offset,
        )
        if len(records[name]) < 32:
            raise ValueError(f"{name} has only {len(records[name])} teams; no pool was written")
    for name in POOL_NAMES:
        write_pool(args.out, name, records[name])
    audits = verify_pools(
        args.out,
        historical_rosters,
        blocked_replays,
        sheets,
        preview_rosters,
        node,
        revalidate=False,
    )
    audit = {
        "format_id": FORMAT_ID,
        "showdown_commit": showdown_commit,
        "seed": args.seed,
        "last_replay_date_utc": args.through.isoformat(),
        "archive_preview_unique_rosters": len(preview_rosters),
        "minimum_replay_rating": CORPUS_RATING,
        "eligible_sheet_observations": len(sheets),
        "sheet_archive_sha256": digest(
            "\n".join(json.dumps(sheet.source(), sort_keys=True) for sheet in sheets)
        ),
        "observed_selection_counts": dict(observed_counts),
        "historical_unique_rosters": len(historical_rosters),
        "historical_md_replay_ids": len(blocked_replays),
        "historical_inputs": inventories,
        "style_targets": STYLE_QUOTA,
        "unfilled_style_slots": shortfalls,
        "source_bank_sizes": {
            name: {style_: len(bank) for style_, bank in bank_.items()}
            for name, bank_ in banks.items()
        },
        "pools": audits,
    }
    write_json(audit_path, audit)
    print(json.dumps(audits, sort_keys=True))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
