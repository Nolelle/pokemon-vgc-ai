"""Refresh the V5 training draw from local public Reg M-D replays.

The frozen V5 test draw and other evaluation rosters are used only as exclusions.
Battle previews supply species frequencies. Existing legal team sets and validated
open team sheets supply the packed teams, with inferred Stat Points for new sheets.
"""

from __future__ import annotations

import argparse
import json
import math
import subprocess
from collections import Counter, defaultdict
from datetime import UTC, datetime
from pathlib import Path
from tempfile import NamedTemporaryFile

import pikapro

from offline.evaluate_md_waves import POOL as EVALUATION_POOL
from selfplay.v5_rollouts import MANIFEST, pools, roster
from tools.build_ladder_team_pool import fill_spreads
from tools.download_replays import DEFAULT_OUT_DIR as REPLAYS
from vgc.config import FORMAT_ID, SHOWDOWN_REPO
from vgc.damage import to_id
from vgc.data import canonical_species_id, load_species
from vgc.node import find_node, node_environment
from vgc.sets import load_usage_spreads

OUTPUT = Path("runs/v5_campaign/meta.json")
MIN_RATING = 1200
DAY = 86400
WINDOW_DAYS = 3
HALF_LIFE_DAYS = 3
MIX = {"baseline": 0.4, "recent_preview": 0.4, "uniform_roster": 0.2}
SIDES = ("p1", "p2")
Roster = tuple[str, ...]
Preview = tuple[int, Roster, list[str]]


def read_json(path: Path):
    return json.loads(path.read_text())


def evaluation_rosters(test: list[tuple[str, float]]) -> tuple[set[Roster], dict[str, int]]:
    directory = MANIFEST.parent
    paths = {
        directory / "md_holdout_manifest.json",
        EVALUATION_POOL / "expanded_manifest.json",
        EVALUATION_POOL / "final_manifest.json",
        *directory.glob("*/holdout_manifest.json"),
        *directory.glob("*holdout*/manifest.json"),
        *directory.glob("*confirmation_pool/manifest.json"),
        *directory.glob("*validation_pool/manifest.json"),
    }
    rosters = {roster(packed) for packed, _ in test}
    counts = {"v5_test": len(rosters)}
    for path in sorted(paths):
        excluded = set()
        for row in read_json(path):
            base = row.get("base_species_roster")
            key = (
                tuple(sorted(base))
                if base
                else roster((path.parent / row["file"]).read_text().strip())
            )
            if len(key) != 6:
                raise ValueError(f"Expected a six-species evaluation roster in {path}")
            excluded.add(key)
        counts[str(path)] = len(excluded)
        rosters.update(excluded)
    return rosters, counts


def preview_roster(species: list[str]) -> Roster | None:
    data = load_species()
    if len(species) != 6 or any(member not in data for member in species):
        return None
    key = tuple(sorted(to_id(data[member].get("baseSpecies", member)) for member in species))
    return key if len(set(key)) == 6 else None


def historical_sheet_cutoff() -> int:
    rows = read_json(MANIFEST)
    manifests = {
        (MANIFEST.parent / row["file"]).parent / "manifest.json"
        for row in rows
        if row.get("source", "").startswith("md_ots:")
    }
    return max(
        (row["uploadtime"] for path in manifests for row in read_json(path)),
        default=0,
    )


def read_replays(directory: Path, reserved: set[Roster], sheet_cutoff: int):
    previews = []
    sheets = {}
    uploads = []
    counts: Counter[str] = Counter()
    for path in sorted(directory.glob(f"{FORMAT_ID}-*.json")):
        try:
            replay = read_json(path)
            if (
                replay["id"] != path.stem
                or replay["formatid"] != FORMAT_ID
                or replay.get("private")
                or replay.get("password")
            ):
                counts["nonpublic_or_wrong_format"] += 1
                continue
            if (replay.get("rating") or 0) < MIN_RATING:
                counts["below_min_rating"] += 1
                continue
            uploaded = int(replay["uploadtime"])
            lines = replay["log"].splitlines()
            if uploaded <= 0:
                raise ValueError("Missing positive replay time")
        except (OSError, ValueError, TypeError, KeyError, AttributeError):
            counts["unreadable"] += 1
            continue
        uploads.append(uploaded)
        members = {side: [] for side in SIDES}
        names = {}
        open_sheets = {}
        for line in lines:
            parts = line.split("|", 3)
            if len(parts) != 4 or parts[2] not in members:
                continue
            _, event, side, details = parts
            if event == "poke":
                species = details.split("|", 1)[0].split(",", 1)[0]
                members[side].append(canonical_species_id(to_id(species)))
            elif event == "player" and details.split("|", 1)[0]:
                names[side] = to_id(details.split("|", 1)[0])
            elif event == "showteam" and uploaded > sheet_cutoff:
                open_sheets[side] = details
        for side in SIDES:
            key = preview_roster(members[side])
            if key is None:
                counts["invalid_preview_sides"] += 1
            elif key in reserved:
                counts["reserved_preview_sides"] += 1
            else:
                previews.append((uploaded, key, members[side]))
                player = names.get(side)
                sheet = open_sheets.get(side)
                rank = (uploaded, path.stem, side)
                if player and sheet and (player not in sheets or rank > sheets[player][0]):
                    sheets[player] = (rank, key, sheet)
    return previews, sheets, uploads, dict(counts)


def showdown_legality(teams: list[str]) -> list[bool] | None:
    """Validate in one process with Showdown's format validator."""
    if not teams:
        return []
    script = """
        const { readFileSync } = require('node:fs');
        const { TeamValidator, Teams } = require(process.argv[1]);
        const validator = TeamValidator.get(process.argv[2]);
        const packed = JSON.parse(readFileSync(0, 'utf8'));
        process.stdout.write(JSON.stringify(packed.map(team => {
            try {
                const unpacked = Teams.unpack(team);
                return Boolean(unpacked && !validator.validateTeam(unpacked));
            } catch {
                return false;
            }
        })));
    """
    try:
        node = find_node()
        result = subprocess.run(
            [node, "-e", script, str((SHOWDOWN_REPO / "dist/sim").resolve()), FORMAT_ID],
            input=json.dumps(teams),
            capture_output=True,
            text=True,
            env=node_environment(node),
            timeout=60,
            check=True,
        )
        verdicts = json.loads(result.stdout)
    except (OSError, RuntimeError, ValueError, subprocess.SubprocessError):
        return None
    if len(verdicts) != len(teams) or not all(isinstance(v, bool) for v in verdicts):
        raise ValueError("Showdown returned malformed legality results")
    return verdicts


def fresh_teams(sheets, reserved: set[Roster], existing: set[str]) -> tuple[list[str], dict]:
    spreads = load_usage_spreads() if sheets else {}
    variants = {}
    for _, key, sheet in sorted(sheets.values(), reverse=True):
        try:
            if roster(sheet) != key or key in reserved:
                continue
            for default in (False, True):
                packed = fill_spreads(sheet, spreads, default=default)
                if packed not in existing and not pikapro.validate(packed, FORMAT_ID):
                    variants[packed] = sheet
        except (IndexError, TypeError, ValueError):
            continue
    verdicts = showdown_legality(list(variants))
    added = []
    accepted = set()
    if verdicts is not None:
        for (packed, sheet), legal in zip(variants.items(), verdicts, strict=True):
            if legal and sheet not in accepted:
                added.append(packed)
                accepted.add(sheet)
    return added, {
        "latest_sheets_per_player": len(sheets),
        "showdown_available": verdicts is not None if variants else None,
        "validated_new_teams": len(added),
    }


def normalize(weights):
    total = sum(weights.values())
    return {key: value / total for key, value in weights.items()} if total else {}


def weight_teams(
    baseline: dict[str, float], fresh: list[str], previews: list[Preview], through: int | None
):
    rosters = {packed: roster(packed) for packed in (*baseline, *fresh)}
    roster_sizes = Counter(rosters.values())
    if len(roster_sizes) < 2:
        raise ValueError("Fewer than two distinct training rosters remain after exclusions")
    frequency: Counter[Roster] = Counter()
    if through is not None:
        for uploaded, key, _ in previews:
            if key in roster_sizes:
                frequency[key] += 2 ** (-(through - uploaded) / (HALF_LIFE_DAYS * DAY))
    recent_rosters = normalize({key: math.sqrt(value) for key, value in frequency.items()})
    baseline_mass = normalize(baseline)
    mix = dict(MIX)
    if not recent_rosters:
        mix["baseline"] += mix["recent_preview"]
        mix["recent_preview"] = 0.0
    train = [
        [
            packed,
            mix["baseline"] * baseline_mass.get(packed, 0)
            + (
                mix["recent_preview"] * recent_rosters.get(key, 0)
                + mix["uniform_roster"] / len(roster_sizes)
            )
            / roster_sizes[key],
        ]
        for packed, key in rosters.items()
    ]
    preview_sizes = Counter(key for _, key, _ in previews)
    metrics = {
        "training_rosters": len(roster_sizes),
        "preview_rosters_seen_in_training": len(frequency),
        "preview_sides_seen_in_training": sum(preview_sizes[key] for key in frequency),
        "effective_team_count": round(1 / sum(weight**2 for _, weight in train), 1),
        "effective_mix": mix,
    }
    return train, metrics


def utc_string(timestamp: int | None):
    return datetime.fromtimestamp(timestamp, UTC).isoformat() if timestamp is not None else None


def trend_summary(previews: list[Preview], through: int | None):
    window = WINDOW_DAYS * DAY
    recent = [] if through is None else [row for row in previews if row[0] > through - window]
    prior = (
        []
        if through is None
        else [row for row in previews if through - 2 * window < row[0] <= through - window]
    )
    recent_usage = Counter(species for _, _, members in recent for species in members)
    prior_usage = Counter(species for _, _, members in prior for species in members)
    species_usage = []
    for key in sorted(recent_usage.keys() | prior_usage.keys()):
        current = 100 * recent_usage[key] / len(recent) if recent else None
        previous = 100 * prior_usage[key] / len(prior) if prior else None
        species_usage.append(
            {
                "species": key,
                "recent_usage_pct": round(current, 2) if current is not None else None,
                "previous_usage_pct": round(previous, 2) if previous is not None else None,
                "change_percentage_points": (
                    round(current - previous, 2)
                    if current is not None and previous is not None
                    else None
                ),
            }
        )
    movers = sorted(
        (row for row in species_usage if row["change_percentage_points"] is not None),
        key=lambda row: -abs(row["change_percentage_points"]),
    )[:15]
    rosters = Counter(key for _, key, _ in recent)
    return {
        "window_days": WINDOW_DAYS,
        "sample": "Local public replay previews after evaluation-roster exclusions",
        "recent_since_exclusive_utc": utc_string(through - window if through is not None else None),
        "previous_since_exclusive_utc": utc_string(
            through - 2 * window if through is not None else None
        ),
        "recent_preview_sides": len(recent),
        "previous_preview_sides": len(prior),
        "recent_distinct_rosters": len(rosters),
        "previous_distinct_rosters": len({key for _, key, _ in prior}),
        "recent_top_10_roster_share_pct": (
            round(100 * sum(count for _, count in rosters.most_common(10)) / len(recent), 2)
            if recent
            else None
        ),
        "most_used_recent_species": sorted(
            (row for row in species_usage if recent_usage[row["species"]]),
            key=lambda row: -row["recent_usage_pct"],
        )[:15],
        "largest_species_usage_changes": movers,
    }


def daily_coverage(uploads: list[int], previews: list[Preview]):
    def utc_day(timestamp: int) -> str:
        return datetime.fromtimestamp(timestamp, UTC).date().isoformat()

    replay_days = Counter(utc_day(timestamp) for timestamp in uploads)
    preview_days = Counter(utc_day(timestamp) for timestamp, _, _ in previews)
    return {
        day: {"replays": replay_days[day], "used_preview_sides": preview_days[day]}
        for day in sorted(replay_days)
    }


def build(directory: Path):
    data = pools()
    reserved, exclusion_sources = evaluation_rosters(data["test"])
    baseline: dict[str, float] = defaultdict(float)
    excluded_count = 0
    for packed, weight in data["train"]:
        if roster(packed) in reserved:
            excluded_count += 1
        else:
            baseline[packed] += weight
    historical = list(baseline)
    showdowns = showdown_legality(historical)
    rust_illegal = {packed for packed in historical if pikapro.validate(packed, FORMAT_ID)}
    showdown_illegal = (
        set()
        if showdowns is None
        else {packed for packed, legal in zip(historical, showdowns, strict=True) if not legal}
    )
    for packed in rust_illegal | showdown_illegal:
        del baseline[packed]

    cutoff = historical_sheet_cutoff()
    previews, sheets, uploads, counts = read_replays(directory, reserved, cutoff)
    fresh, sheet_report = fresh_teams(sheets, reserved, set(historical))
    through = max(uploads, default=None)
    train, sampling = weight_teams(baseline, fresh, previews, through)
    if any(roster(packed) in reserved for packed, _ in train):
        raise ValueError("Training pool overlaps an evaluation roster")
    return {
        "format": FORMAT_ID,
        "train": train,
        "training_teams": len(train),
        "baseline_training_teams": len(baseline),
        "excluded_count": excluded_count,
        "excluded_baseline_validation": len(rust_illegal | showdown_illegal),
        "baseline_rejected_by_rust": len(rust_illegal),
        "baseline_rejected_by_showdown": len(showdown_illegal) if showdowns is not None else None,
        "showdown_baseline_validation": showdowns is not None,
        "reserved_roster_count": len(reserved),
        "reserved_sources": exclusion_sources,
        "replays": {
            "directory": str(directory),
            "min_rating": MIN_RATING,
            "replay_count": len(uploads),
            "used_preview_sides": len(previews),
            "earliest_utc": utc_string(min(uploads, default=None)),
            "latest_utc": utc_string(through),
            "daily_coverage_utc": daily_coverage(uploads, previews),
            **counts,
        },
        "open_team_sheets": {
            "after_utc": utc_string(cutoff),
            "stat_points_inferred": True,
            **sheet_report,
        },
        "sampling": {
            "recency_half_life_days": HALF_LIFE_DAYS,
            "frequency_transform": "square root of recency-weighted roster counts",
            **sampling,
        },
        "trends": trend_summary(previews, through),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--replays-dir", type=Path, default=REPLAYS)
    parser.add_argument("--out", type=Path, default=OUTPUT, help="Output JSON file")
    args = parser.parse_args()
    result = build(args.replays_dir)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(mode="w", dir=args.out.parent, delete=False) as temporary:
        temporary_path = Path(temporary.name)
        try:
            json.dump(result, temporary, indent=2)
            temporary.write("\n")
            temporary.close()
            temporary_path.replace(args.out)
        finally:
            temporary_path.unlink(missing_ok=True)
    print(
        f"{result['training_teams']} training teams, "
        f"{result['open_team_sheets']['validated_new_teams']} new sheets, "
        f"{result['replays']['replay_count']} rated replays, "
        f"{result['excluded_count']} training teams excluded by roster. "
        f"Wrote {args.out}."
    )


if __name__ == "__main__":
    main()
