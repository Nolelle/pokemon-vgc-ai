#!/usr/bin/env python
"""Build data/usage/spreads.json (per-species top Stat Point spreads) from a raw Smogon
chaos usage-stats export.

`vgc.sets.opponent_state` uses data/usage/spreads.json to guess an opponent's hidden
Stat Point spread/nature (Open Team Sheets reveal species/item/ability/moves but never
Stat Points -- see vgc/sets.py's module docstring) instead of falling back to
`vgc.stats.default_opponent_spread`/`default_opponent_nature`'s generic heuristic.

Input: a standard Smogon chaos-stats JSON (`{"data": {species: {"Spreads": {"Nature:
hp/atk/def/spa/spd/spe": weight, ...}, ...}, ...}}`) -- see
https://www.smogon.com/stats/ for the general shape; this project's copy is downloaded
manually into data/usage/ (there's no in-repo scraper) since it's regenerated
infrequently and doesn't need to track the live ladder in real time.

Output schema (consumed by `vgc.sets.load_usage_spreads`), per id-normalized species,
the top `--top-n` spreads by usage weight:

    {"garchomp": [{"sp": {"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32},
                    "nature": "jolly", "weight": 0.42}, ...], ...}

`weight` here is normalized to that spread's *share* of the species' total observed
spread weight (0-1, sums to <=1 across all of a species' spreads, not just the kept top
N) -- e.g. 0.42 means "42% of recorded Garchomp sightings ran this exact spread". This
is more meaningful than the chaos file's raw (unnormalized, battle-count-weighted)
numbers, and `vgc.sets._usage_spread_for_species` only needs relative ordering (it picks
max-weight) so any monotonic rescaling would have worked -- this one is chosen because
it's also directly readable as a probability if a future caller wants to sample instead
of argmax.

Usage:
    .venv/bin/python tools/build_usage_spreads.py
    .venv/bin/python tools/build_usage_spreads.py --input data/usage/other.json --top-n 5

Default input is the M-C chaos dump `data/usage/gen9championsvgc2026regmc-1760.json`
(Smogon 2026-09, 1760 cutoff, 1.63M battles). The previous M-B build is kept as
`data/usage/spreads_regmb.json` (from `gen9championsvgc2026regmb-1760.json`) for A/Bs.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vgc.config import DATA_DIR, FORMAT_ID  # noqa: E402
from vgc.damage import to_id  # noqa: E402
from vgc.data import load_moves, load_natures, load_species  # noqa: E402
from vgc.stats import STAT_IDS, validate_spread  # noqa: E402

_MD_INPUT = REPO_ROOT / "data" / "usage" / f"{FORMAT_ID}-1760.json"
_MC_INPUT = REPO_ROOT / "data" / "usage" / "gen9championsvgc2026regmc-1760.json"
DEFAULT_INPUT = _MD_INPUT if _MD_INPUT.exists() else _MC_INPUT
DEFAULT_OUTPUT = REPO_ROOT / "data" / "usage" / "spreads.json"
DEFAULT_TOP_N = 3

# "Nature:hp/atk/def/spa/spd/spe" -- the chaos file's per-spread key format. Stat order
# matches the standard EV-order convention Smogon chaos stats use across every format
# (HP/Atk/Def/SpA/SpD/Spe), which is also STAT_IDS' order here.
_SPREAD_KEY_RE = re.compile(r"^([A-Za-z]+):(\d+)/(\d+)/(\d+)/(\d+)/(\d+)/(\d+)$")


def parse_spread_key(key: str) -> tuple[str, dict[str, int]] | None:
    """Parse one "Nature:h/a/d/sa/sd/s" chaos-file key into (nature_id, sp_spread).

    Returns None for a key that doesn't match the expected shape (defensive -- chaos
    files occasionally carry odd/legacy entries; skip rather than crash the whole build).
    """
    match = _SPREAD_KEY_RE.match(key)
    if match is None:
        return None
    nature_name = match.group(1)
    values = [int(v) for v in match.groups()[1:]]
    sp = dict(zip(STAT_IDS, values, strict=True))
    return to_id(nature_name), sp


def build_spreads(raw: dict, top_n: int) -> dict[str, list[dict[str, object]]]:
    result: dict[str, list[dict[str, object]]] = {}
    for species_name, entry in raw.get("data", {}).items():
        raw_spreads = entry.get("Spreads") or {}
        parsed: list[tuple[str, dict[str, int], float]] = []
        for key, weight in raw_spreads.items():
            if weight <= 0:
                continue
            parsed_key = parse_spread_key(key)
            if parsed_key is None:
                continue
            nature, sp = parsed_key
            parsed.append((nature, sp, float(weight)))
        if not parsed:
            continue

        total_weight = sum(weight for _, _, weight in parsed)
        if total_weight <= 0:
            continue

        parsed.sort(key=lambda item: item[2], reverse=True)
        top = parsed[:top_n]

        species_id = to_id(species_name)
        result[species_id] = [
            {"sp": sp, "nature": nature, "weight": weight / total_weight}
            for nature, sp, weight in top
        ]
    return result


def infer_spread_from_set(
    species_id: str,
    nature: str,
    moves: list[str] | tuple[str, ...] = (),
) -> dict[str, int]:
    """Infer a legal 66-SP Champions spread consistent with `(species, nature, moves)`."""
    species_db = load_species()
    natures_db = load_natures()
    moves_db = load_moves()

    entry = species_db.get(species_id) or {}
    base_stats = entry.get("baseStats") or {"hp": 80, "atk": 80, "def": 80, "spa": 80, "spd": 80, "spe": 70}
    nat_entry = natures_db.get(to_id(nature)) or {}
    plus = nat_entry.get("plus")
    minus = nat_entry.get("minus")

    phys_cnt = 0
    spec_cnt = 0
    for mv in moves:
        cat = str((moves_db.get(to_id(mv)) or {}).get("category") or "").lower()
        if cat == "physical":
            phys_cnt += 1
        elif cat == "special":
            spec_cnt += 1

    # Purely defensive natures prioritize HP + defenses instead of blind offensive dump.
    if plus in ("def", "spd"):
        other_def = "spd" if plus == "def" else "def"
        sp = {"hp": 32, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
        sp[plus] = 18
        sp[other_def] = 16
        validate_spread(sp)
        return sp

    if plus == "spa" or minus == "atk":
        off = "spa"
    elif plus == "atk" or minus == "spa":
        off = "atk"
    elif phys_cnt > spec_cnt:
        off = "atk"
    elif spec_cnt > phys_cnt:
        off = "spa"
    else:
        off = "atk" if int(base_stats.get("atk", 0)) >= int(base_stats.get("spa", 0)) else "spa"

    base_spe = int(base_stats.get("spe", 70))
    sp = {"hp": 0, "atk": 0, "def": 0, "spa": 0, "spd": 0, "spe": 0}
    if plus == "spe" or (minus != "spe" and base_spe >= 85):
        sp["hp"] = 2
        sp[off] = 32
        sp["spe"] = 32
    elif minus == "spe":
        sp["hp"] = 32
        sp[off] = 32
        sp["def" if off == "atk" else "spd"] = 2
    else:
        sp["hp"] = 32
        sp[off] = 32
        sp["spe"] = 2
    validate_spread(sp)
    return sp


def _scan_replays_for_ots(
    replays_dir: Path,
) -> tuple[dict[str, Counter[str]], dict[str, dict[str, list[str]]]]:
    """Scan `|showteam|` lines for `(species -> Counter(nature))` and sample moves."""
    natures_by_sp: dict[str, Counter[str]] = {}
    moves_by_sp: dict[str, Counter[str]] = {}
    if not replays_dir.exists():
        return natures_by_sp, {}
    for path in sorted(replays_dir.glob("*-*.json")):
        try:
            replay = json.loads(path.read_text())
        except Exception:
            continue
        for line in str(replay.get("log") or "").splitlines():
            if not line.startswith("|showteam|"):
                continue
            _, _, _side, team = line.split("|", 3)
            for member in team.split("]"):
                fields = member.split("|")
                if len(fields) < 6:
                    continue
                sp_id = to_id(fields[1] or fields[0])
                nat_id = to_id(fields[5]) or "serious"
                if not sp_id:
                    continue
                natures_by_sp.setdefault(sp_id, Counter())[nat_id] += 1
                mv_cnt = moves_by_sp.setdefault(sp_id, Counter())
                for mv in fields[4].split(","):
                    mid = to_id(mv)
                    if mid:
                        mv_cnt[mid] += 1
    top_moves = {sp: [m for m, _ in cnt.most_common(4)] for sp, cnt in moves_by_sp.items()}
    return natures_by_sp, top_moves


def supplement_missing_species(
    spreads: dict[str, list[dict[str, Any]]],
    *,
    priors_path: Path | None = None,
    replays_dir: Path | None = None,
    top_n: int = 3,
) -> int:
    """Populate legal 66-SP spreads for species missing from Smogon chaos stats."""
    species_db = load_species()
    priors_species: dict[str, Any] = {}
    if priors_path is not None and priors_path.exists():
        priors_species = (json.loads(priors_path.read_text()).get("species") or {})
    ots_natures, ots_moves = (
        _scan_replays_for_ots(replays_dir) if replays_dir is not None else ({}, {})
    )

    mega_by_base: dict[str, list[str]] = {}
    for sp_id, entry in species_db.items():
        if entry.get("requiredItem") and entry.get("baseSpecies"):
            base_id = to_id(entry["baseSpecies"])
            if sp_id in spreads:
                mega_by_base.setdefault(base_id, []).append(sp_id)

    added = 0
    for species_id, entry in sorted(species_db.items()):
        if species_id in spreads:
            continue
        prior_entry = priors_species.get(species_id)
        nat_counts = ots_natures.get(species_id)
        mega_sources = mega_by_base.get(species_id, [])
        if prior_entry is None and not nat_counts and not mega_sources:
            continue

        prior_moves = [
            m
            for m, _cnt in sorted(
                ((prior_entry or {}).get("moves") or {}).items(), key=lambda kv: -kv[1]
            )[:6]
        ]
        sample_moves = ots_moves.get(species_id) or prior_moves
        candidates: list[tuple[str, dict[str, int], float]] = []

        moves_db = load_moves()
        phys = sum(
            1 for m in sample_moves if (moves_db.get(to_id(m)) or {}).get("category") == "Physical"
        )
        spec = sum(
            1 for m in sample_moves if (moves_db.get(to_id(m)) or {}).get("category") == "Special"
        )
        base_stats = entry.get("baseStats") or {}
        use_phys = (
            phys > spec
            if phys != spec
            else int(base_stats.get("atk", 0)) >= int(base_stats.get("spa", 0))
        )
        base_spe = int(base_stats.get("spe", 70))
        if base_spe >= 85:
            nat_plan = (
                [("jolly", 0.55), ("adamant", 0.35), ("careful", 0.10)]
                if use_phys
                else [("timid", 0.55), ("modest", 0.35), ("calm", 0.10)]
            )
        elif base_spe <= 55:
            nat_plan = (
                [("adamant", 0.50), ("brave", 0.30), ("impish", 0.20)]
                if use_phys
                else [("modest", 0.50), ("quiet", 0.30), ("calm", 0.20)]
            )
        else:
            nat_plan = (
                [("adamant", 0.50), ("jolly", 0.35), ("careful", 0.15)]
                if use_phys
                else [("modest", 0.50), ("timid", 0.35), ("calm", 0.15)]
            )

        if nat_counts:
            # Blend observed OTS nature counts with a gentle Dirichlet-style pseudo-count prior
            # so single-replay species still preserve genuine hidden-spread uncertainty (<1.0).
            raw_tot = float(sum(cnt for _n, cnt in nat_counts.most_common(top_n)))
            by_key: dict[tuple[str, tuple[tuple[str, int], ...]], tuple[str, dict[str, int], float]] = {}
            for nat, cnt in nat_counts.most_common(top_n):
                sp = infer_spread_from_set(species_id, nat, sample_moves)
                key = (nat, tuple(sorted(sp.items())))
                w = (float(cnt) / max(raw_tot, 1.0)) * 0.85
                prev = by_key.get(key)
                by_key[key] = (nat, sp, (prev[2] if prev else 0.0) + w)
            for nat, prior_w in nat_plan:
                if len(by_key) >= max(2, top_n):
                    break
                sp = infer_spread_from_set(species_id, nat, sample_moves)
                key = (nat, tuple(sorted(sp.items())))
                if key not in by_key:
                    by_key[key] = (nat, sp, prior_w * 0.15)
            candidates = sorted(by_key.values(), key=lambda x: -x[2])[:top_n]
        elif mega_sources:
            for row in spreads[mega_sources[0]][:top_n]:
                sp = dict(row["sp"])
                validate_spread(sp)
                candidates.append((str(row["nature"]), sp, float(row.get("weight", 1.0))))
        else:
            for nat, w in nat_plan[:top_n]:
                sp = infer_spread_from_set(species_id, nat, sample_moves)
                candidates.append((nat, sp, w))

        if not candidates:
            continue
        tot_w = sum(w for _, _, w in candidates)
        spreads[species_id] = [
            {"sp": sp, "nature": nat, "weight": round(w / max(tot_w, 1e-9), 6)}
            for nat, sp, w in candidates
        ]
        added += 1
    return added


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", type=Path, default=DEFAULT_INPUT, help="raw Smogon chaos-stats JSON")
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--top-n", type=int, default=DEFAULT_TOP_N, help="spreads to keep per species")
    parser.add_argument(
        "--supplement-from-priors",
        type=Path,
        default=None,
        help="optional set_priors.json to synthesize legal spreads for species absent from chaos stats",
    )
    parser.add_argument(
        "--supplement-from-replays",
        type=Path,
        default=None,
        help="optional replays dir with |showteam| sheets to weight missing-species natures",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()
    if not args.input.exists():
        print(f"{args.input} not found", file=sys.stderr)
        return 1

    with args.input.open() as file:
        raw = json.load(file)

    spreads = build_spreads(raw, args.top_n)
    added = 0
    if args.supplement_from_priors is not None or args.supplement_from_replays is not None:
        added = supplement_missing_species(
            spreads,
            priors_path=args.supplement_from_priors,
            replays_dir=args.supplement_from_replays,
            top_n=args.top_n,
        )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(spreads, indent=2, sort_keys=True))

    print(f"wrote {len(spreads)} species to {args.output} (supplemented {added} missing species)")
    # Spot-check: report how many species from data/champions/species.json (the format's
    # actual legal pool) got a usage spread, since the chaos file is drawn from the live
    # ladder and may not cover every legal species evenly.
    if DATA_DIR.joinpath("species.json").exists():
        from vgc.data import load_species

        species_ids = set(load_species().keys())
        covered = species_ids & set(spreads)
        print(f"covers {len(covered)}/{len(species_ids)} known species ids")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
