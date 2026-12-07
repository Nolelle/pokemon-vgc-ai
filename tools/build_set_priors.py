#!/usr/bin/env python
"""Build `data/usage/set_priors.json` -- per-species move/item/ability frequencies
aggregated from the downloaded replay corpus (`tools/download_replays.py`'s output) --
consumed by `vgc.sets.opponent_move_ids` to fill UNREVEALED opponent moves.

Reuses `vgc.replay_parse.parse_replay` (the same turn-by-turn protocol walker
`tools/parse_replays.py` uses) rather than re-implementing any protocol parsing --
this tool only adds the aggregation step on top of that module's already-normalized
per-decision records (species/move ids are already `vgc.damage.to_id`-normalized and
megas already resolved back to their base species by `vgc.replay_parse._resolve_species`
before they ever reach a record, so this tool doesn't need to think about mega forms at
all).

Per (replay, player), a species is counted as "appeared" at most once (from any
`active`/`bench` entry seen across that player's decision records), and each move it's
seen to USE is counted at most once per game (a Pokemon repeating Protect five times in
one game shouldn't inflate Protect's prior 5x relative to a Pokemon that used four
different moves once each) -- items/abilities take the LAST non-null value revealed for
that species in that game (rare mid-game changes like Trick don't get to multi-count).

Output schema (deterministic -- keys sorted):

    {"meta": {"corpus_size": 2939, "generated_from_replays": 2900, "min_rating": 1000,
              "min_rating_found": 1002},
     "species": {"garchomp": {"appearances": 812,
                               "moves": {"protect": 640, "earthquake": 705, ...},
                               "items": {"lifeorb": 210, ...},
                               "abilities": {"roughskin": 800, ...}},
                 ...}}

Usage:
    .venv/bin/python tools/build_set_priors.py
    .venv/bin/python tools/build_set_priors.py --min-rating 1200

The default `--replays-dir` is `data/replays/<FORMAT_ID>/`. The checked-in file was
rebuilt from the M-C corpus on 2026-09-30 with `--min-rating 1200` (`corpus_size:
14445`); the earlier file was M-B (`corpus_size: 2939`). Mix formats only with an explicit format id on the dataset.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT / "src"))

from vgc.config import DATA_DIR, FORMAT_ID  # noqa: E402
from vgc.damage import to_id  # noqa: E402
from vgc.data import load_items, load_moves  # noqa: E402
from vgc.replay_parse import (  # noqa: E402
    _parse_position,
    _resolve_species,
    _species_from_details,
    parse_replay,
)

DEFAULT_REPLAYS_DIR = REPO_ROOT / "data" / "replays" / FORMAT_ID
DEFAULT_OUT_PATH = DATA_DIR.parent / "usage" / "set_priors.json"
_MD_OTS_POOL_DIR = REPO_ROOT / "data" / "selfplay" / "md_ots_pool"
_LEGACY_OTS_POOL_DIR = REPO_ROOT / "data" / "selfplay" / "v3b_nov_meta_pool"
DEFAULT_OTS_POOL_DIR = _MD_OTS_POOL_DIR if _MD_OTS_POOL_DIR.is_dir() else _LEGACY_OTS_POOL_DIR
_MD_CHAOS_JSON = DATA_DIR.parent / "usage" / f"{FORMAT_ID}-1760.json"
_MC_CHAOS_JSON = DATA_DIR.parent / "usage" / "gen9championsvgc2026regmc-1760.json"
DEFAULT_CHAOS_JSON = _MD_CHAOS_JSON if _MD_CHAOS_JSON.exists() else _MC_CHAOS_JSON
# Ladder norms matter more than elite-only play here (we FACE the whole ladder, not
# just its top), so the default keeps essentially every rated game rather than
# restricting to a high-rating slice the way a "best play" usage stat might.
DEFAULT_MIN_RATING = 1000
MAX_JOINT_CONFIGURATIONS_PER_SPECIES = 30
_CHOICE_ITEMS = frozenset({"choiceband", "choicespecs", "choicescarf"})
_CHOICE_ALLOWED_STATUS_MOVES = frozenset(
    {"trick", "switcheroo", "sleeptalk", "memento", "healingwish", "partingshot", "teleport"}
)
_TRANSFER_ITEM_SOURCES = (
    "[from] move: trick",
    "[from] move: switcheroo",
    "[from] move: bestow",
    "[from] ability: pickpocket",
    "[from] ability: magician",
)


def _extract_log_reveals(
    log: str,
    legal_items: dict[str, Any] | None = None,
) -> tuple[dict[str, dict[str, str]], dict[str, dict[str, str]]]:
    """Extract starting items (including consumed ``|-enditem|``) and abilities from raw log.

    ``replay_parse.parse_replay`` intentionally clears ``mon.item`` to ``None`` on
    ``|-enditem|`` and skips consumable ``[from] item:`` triggers so decision snapshots
    reflect remaining items. For prior counting we want each species' *starting* item in
    that game (first revealed item before any Trick/Switcheroo).
    """
    items_db = legal_items if legal_items is not None else load_items()
    active: dict[str, list[str | None]] = {"p1": [None, None], "p2": [None, None]}
    nicknames: dict[str, dict[str, str]] = {"p1": {}, "p2": {}}
    first_items: dict[str, dict[str, str]] = {"p1": {}, "p2": {}}
    abilities: dict[str, dict[str, str]] = {"p1": {}, "p2": {}}

    def _record_item(side: str, species_id: str | None, raw_item: str) -> None:
        if not species_id:
            return
        item_id = to_id(raw_item)
        if item_id and item_id in items_db:
            first_items[side].setdefault(species_id, item_id)

    def _record_ability(side: str, species_id: str | None, raw_ability: str) -> None:
        if not species_id:
            return
        ab_id = to_id(raw_ability)
        if ab_id:
            abilities[side].setdefault(species_id, ab_id)

    for line in log.splitlines():
        if not line or line == "|":
            continue
        parts = line.split("|")
        if len(parts) < 2:
            continue
        tag = parts[1]

        if tag in ("switch", "drag", "replace") and len(parts) >= 4:
            side, slot, name = _parse_position(parts[2])
            if side in ("p1", "p2") and slot is not None:
                species_id, _ = _resolve_species(_species_from_details(parts[3]))
                if species_id:
                    active[side][slot] = species_id
                    if name:
                        nicknames[side][name] = species_id
            continue

        if tag == "swap" and len(parts) >= 4:
            side, old_slot, _ = _parse_position(parts[2])
            if side in ("p1", "p2") and old_slot is not None:
                try:
                    new_slot = int(parts[3])
                except ValueError:
                    continue
                if 0 <= new_slot < 2 and new_slot != old_slot:
                    a = active[side]
                    a[old_slot], a[new_slot] = a[new_slot], a[old_slot]
            continue

        if tag == "faint" and len(parts) >= 3:
            side, slot, _ = _parse_position(parts[2])
            if side in ("p1", "p2") and slot is not None:
                active[side][slot] = None
            continue

        if tag == "-mega" and len(parts) >= 5:
            side, slot, _ = _parse_position(parts[2])
            if side in ("p1", "p2") and slot is not None:
                _record_item(side, active[side][slot], parts[4])
            continue

        if tag == "-enditem" and len(parts) >= 4:
            side, slot, name = _parse_position(parts[2])
            if side in ("p1", "p2"):
                sp = active[side][slot] if slot is not None else nicknames[side].get(name)
                _record_item(side, sp, parts[3])
            continue

        if tag == "-item" and len(parts) >= 4:
            low = line.lower()
            if any(src in low for src in _TRANSFER_ITEM_SOURCES):
                continue
            side, slot, name = _parse_position(parts[2])
            if side in ("p1", "p2"):
                sp = active[side][slot] if slot is not None else nicknames[side].get(name)
                _record_item(side, sp, parts[3])
            continue

        if tag == "-ability" and len(parts) >= 4:
            extra = [p for p in parts[4:]]
            if any(p.startswith("[from] move:") for p in extra):
                continue
            side, slot, name = _parse_position(parts[2])
            if side in ("p1", "p2"):
                sp = active[side][slot] if slot is not None else nicknames[side].get(name)
                if any(p.startswith("[from] ability: Trace") for p in extra):
                    _record_ability(side, sp, "trace")
                elif not any(p.startswith("[from] ability:") for p in extra):
                    _record_ability(side, sp, parts[3])
            continue

        if "[from]" in line and "[from] move:" not in line and len(parts) >= 3:
            if "[from] item:" in line:
                target = (
                    line.split("[of]", 1)[1]
                    if "[of]" in line and tag == "-damage"
                    else parts[2]
                )
                tside, tslot, _ = _parse_position(target.strip(" |"))
                if tside in ("p1", "p2") and tslot is not None:
                    raw_val = line.split("[from] item:", 1)[1].split("|", 1)[0].strip(" |")
                    _record_item(tside, active[tside][tslot], raw_val)
            if "[from] ability:" in line:
                target = line.split("[of]", 1)[1] if "[of]" in line else parts[2]
                tside, tslot, _ = _parse_position(target.strip(" |"))
                if tside in ("p1", "p2") and tslot is not None:
                    raw_val = line.split("[from] ability:", 1)[1].split("|", 1)[0].strip(" |")
                    _record_ability(tside, active[tside][tslot], raw_val)

    return first_items, abilities


def _aggregate_replay(
    records: list[dict],
    move_counts: dict[str, Counter],
    item_counts: dict[str, Counter],
    ability_counts: dict[str, Counter],
    appearance_counts: Counter,
    configuration_counts: dict[str, Counter] | None = None,
    *,
    raw_log: str | None = None,
    legal_items: dict[str, Any] | None = None,
) -> None:
    """Mutates the four aggregator dicts in place from one replay's decision records
    (`vgc.replay_parse.ParsedReplay.records`), optionally augmented with raw-log
    consumed-item reveals (`|-enditem|`, etc.).
    """
    log_items, log_abilities = (
        _extract_log_reveals(raw_log, legal_items=legal_items)
        if raw_log
        else ({"p1": {}, "p2": {}}, {"p1": {}, "p2": {}})
    )
    for player in ("p1", "p2"):
        appeared: set[str] = set()
        moves_seen: dict[str, set[str]] = defaultdict(set)
        last_item: dict[str, str] = {}
        last_ability: dict[str, str] = {}

        for record in records:
            if record["player"] != player:
                continue
            state = record.get("state") or {}
            our = state.get("our") or {}
            active = our.get("active") or []
            for slot_index, mon in enumerate(active):
                if not mon:
                    continue
                species_id = mon["species"]
                appeared.add(species_id)
                if mon.get("item"):
                    last_item[species_id] = mon["item"]
                if mon.get("ability"):
                    last_ability[species_id] = mon["ability"]
                if record["decision_kind"] == "turn":
                    action = (record.get("action") or {}).get(f"slot{slot_index}")
                    if action and action.get("kind") == "move" and action.get("move_id"):
                        moves_seen[species_id].add(action["move_id"])
            for bench_mon in our.get("bench") or []:
                species_id = bench_mon.get("species_id") or bench_mon.get("species")
                if species_id:
                    appeared.add(species_id)

        # Merge raw-log reveals (captures consumed |-enditem| items and end-of-game reveals).
        for species_id, item_id in log_items.get(player, {}).items():
            if species_id in appeared and item_id:
                last_item[species_id] = item_id
        for species_id, ab_id in log_abilities.get(player, {}).items():
            if species_id in appeared and ab_id:
                last_ability.setdefault(species_id, ab_id)

        for species_id in appeared:
            appearance_counts[species_id] += 1
        for species_id, move_ids in moves_seen.items():
            for move_id in move_ids:
                move_counts[species_id][move_id] += 1
        for species_id, item in last_item.items():
            item_counts[species_id][item] += 1
        for species_id, ability in last_ability.items():
            ability_counts[species_id][ability] += 1
        if configuration_counts is not None:
            for species_id in appeared:
                moves = tuple(sorted(moves_seen.get(species_id, set())))
                item = last_item.get(species_id, "")
                ability = last_ability.get(species_id, "")
                if moves or item or ability:
                    configuration_counts[species_id][(moves, item, ability)] += 1


def _load_ots_pool_priors(
    ots_dir: Path | None, legal_items: dict[str, Any]
) -> tuple[
    dict[str, Counter[str]],
    dict[str, Counter[str]],
    dict[str, Counter[tuple[tuple[str, ...], str, str]]],
    int,
]:
    if ots_dir is None or not ots_dir.is_dir():
        return {}, {}, {}, 0
    from poke_env.teambuilder.teambuilder import Teambuilder

    ots_items: dict[str, Counter[str]] = defaultdict(Counter)
    ots_abilities: dict[str, Counter[str]] = defaultdict(Counter)
    ots_configs: dict[str, Counter[tuple[tuple[str, ...], str, str]]] = defaultdict(Counter)
    team_count = 0
    for path in sorted(ots_dir.glob("*.packed.txt")):
        text = path.read_text().strip()
        if not text:
            continue
        team_count += 1
        for entry in Teambuilder.parse_packed_team(text):
            raw_sp = to_id(entry.species or entry.nickname)
            if not raw_sp:
                continue
            species_id, _ = _resolve_species(raw_sp)
            item_id = to_id(entry.item)
            if item_id not in legal_items:
                item_id = ""
            ab_id = to_id(entry.ability)
            moves = tuple(sorted({to_id(m) for m in (entry.moves or ()) if to_id(m)}))
            if item_id:
                ots_items[species_id][item_id] += 1
            if ab_id:
                ots_abilities[species_id][ab_id] += 1
            if moves or item_id or ab_id:
                ots_configs[species_id][(moves, item_id, ab_id)] += 1
    return ots_items, ots_abilities, ots_configs, team_count


def _load_chaos_priors(
    chaos_path: Path | None, legal_items: dict[str, Any]
) -> tuple[dict[str, dict[str, float]], dict[str, dict[str, float]]]:
    if chaos_path is None or not chaos_path.is_file():
        return {}, {}
    payload = json.loads(chaos_path.read_text())
    data = payload.get("data") or {}
    chaos_items: dict[str, dict[str, float]] = defaultdict(dict)
    chaos_abilities: dict[str, dict[str, float]] = defaultdict(dict)
    for raw_name, entry in data.items():
        species_id, _ = _resolve_species(to_id(raw_name))
        if not species_id:
            continue
        for raw_item, val in (entry.get("Items") or {}).items():
            item_id = to_id(raw_item)
            if item_id and item_id in legal_items and float(val) > 0.0:
                chaos_items[species_id][item_id] = chaos_items[species_id].get(item_id, 0.0) + float(val)
        for raw_ab, val in (entry.get("Abilities") or {}).items():
            ab_id = to_id(raw_ab)
            if ab_id and float(val) > 0.0:
                chaos_abilities[species_id][ab_id] = chaos_abilities[species_id].get(ab_id, 0.0) + float(val)
    return chaos_items, chaos_abilities


def _normalize_dist(raw: dict[str, float] | Counter[str]) -> dict[str, float]:
    total = sum(max(0.0, float(v)) for v in raw.values())
    if total <= 0.0:
        return {}
    return {k: max(0.0, float(v)) / total for k, v in raw.items() if float(v) > 0.0}


def _item_compatible_with_moves(
    item_id: str,
    moves: tuple[str, ...],
    moves_db: dict[str, Any],
) -> bool:
    """Return False when a Choice item or Assault Vest contradicts known Status moves."""
    if item_id == "assaultvest":
        return not any((moves_db.get(m) or {}).get("category") == "Status" for m in moves)
    if item_id in _CHOICE_ITEMS:
        return not any(
            (moves_db.get(m) or {}).get("category") == "Status"
            and m not in _CHOICE_ALLOWED_STATUS_MOVES
            for m in moves
        )
    return True


def _blend_counts(
    species_id: str,
    appearances: int,
    replay_counts: Counter[str],
    ots_counts: Counter[str],
    chaos_weights: dict[str, float],
    *,
    chaos_prior_strength: float = 8.0,
    max_replay_weight: float = 0.20,
    scale_replay_by_reveal_rate: bool = False,
) -> dict[str, int]:
    """Blend unbiased full-sheet distributions (OTS + Chaos) with replay counts."""
    ots_n = sum(ots_counts.values())
    ots_dist = _normalize_dist(ots_counts)
    chaos_dist = _normalize_dist(chaos_weights)
    sheet_dist: dict[str, float] = {}
    if ots_dist and chaos_dist:
        ots_w = ots_n / (ots_n + max(1e-6, chaos_prior_strength))
        chaos_w = 1.0 - ots_w
        for k in set(ots_dist) | set(chaos_dist):
            sheet_dist[k] = ots_w * ots_dist.get(k, 0.0) + chaos_w * chaos_dist.get(k, 0.0)
    elif ots_dist:
        sheet_dist = ots_dist
    elif chaos_dist:
        sheet_dist = chaos_dist

    replay_dist = _normalize_dist(replay_counts)
    if not sheet_dist:
        return dict(replay_counts)
    if replay_dist:
        if scale_replay_by_reveal_rate:
            reveal_rate = min(1.0, sum(replay_counts.values()) / max(1, appearances))
            replay_w = max_replay_weight * (reveal_rate ** 2)
        else:
            replay_w = max_replay_weight
        # Full-sheet data has zero observation bias toward Life Orb / Leftovers / activated
        # abilities, while replay observations capture recent ladder shifts when revealed
        # reliably across appearances.
        combined = {
            k: (1.0 - replay_w) * sheet_dist.get(k, 0.0) + replay_w * replay_dist.get(k, 0.0)
            for k in set(sheet_dist) | set(replay_dist)
        }
    else:
        combined = sheet_dist

    scale = max(1, appearances)
    out: dict[str, int] = {}
    for k, prob in combined.items():
        cnt = int(round(scale * prob))
        if cnt > 0:
            out[k] = cnt
    return out or dict(replay_counts)


def _rebalance_configurations(
    replay_configs: Counter[tuple[tuple[str, ...], str, str]],
    ots_configs: Counter[tuple[tuple[str, ...], str, str]],
    merged_items: dict[str, int],
    appearances: int,
    moves_db: dict[str, Any],
) -> Counter[tuple[tuple[str, ...], str, str]]:
    """Distribute silent replay sets and align joint configs with ``merged_items``."""
    total_merged = sum(v for v in merged_items.values() if v > 0)
    if total_merged <= 0:
        return Counter(replay_configs)

    item_buckets: dict[str, dict[tuple[tuple[str, ...], str], float]] = defaultdict(
        lambda: defaultdict(float)
    )
    ots_total = sum(ots_configs.values())
    if ots_total > 0:
        ots_scale = max(1.0, appearances / float(ots_total))
        for (moves, item_id, ab_id), cnt in ots_configs.items():
            if item_id and cnt > 0:
                item_buckets[item_id][(moves, ab_id)] += float(cnt) * ots_scale

    for (moves, item_id, ab_id), cnt in replay_configs.items():
        if cnt <= 0:
            continue
        if item_id:
            item_buckets[item_id][(moves, ab_id)] += float(cnt)
        else:
            compat = {
                it: float(w)
                for it, w in merged_items.items()
                if w > 0 and _item_compatible_with_moves(it, moves, moves_db)
            }
            if not compat:
                compat = {it: float(w) for it, w in merged_items.items() if w > 0}
            compat_total = sum(compat.values())
            if compat_total > 0.0:
                for it, w in compat.items():
                    item_buckets[it][(moves, ab_id)] += float(cnt) * (w / compat_total)

    out: Counter[tuple[tuple[str, ...], str, str]] = Counter()
    for item_id, target_cnt in merged_items.items():
        if target_cnt <= 0:
            continue
        bucket = item_buckets.get(item_id)
        if not bucket:
            continue
        bucket_sum = sum(bucket.values())
        if bucket_sum <= 0.0:
            continue
        scale = float(target_cnt) / bucket_sum
        for (moves, ab_id), weight in bucket.items():
            rounded = int(round(weight * scale))
            if rounded > 0:
                out[(moves, item_id, ab_id)] += rounded

    return out or Counter(replay_configs)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument(
        "--replays-dir",
        type=Path,
        default=DEFAULT_REPLAYS_DIR,
        help="directory of downloaded <id>.json replays (default: %(default)s)",
    )
    parser.add_argument(
        "--out",
        type=Path,
        default=DEFAULT_OUT_PATH,
        help="output path for set_priors.json (default: %(default)s)",
    )
    parser.add_argument(
        "--min-rating",
        type=int,
        default=DEFAULT_MIN_RATING,
        help="skip replays rated below this, and null-rated replays (default: %(default)s)",
    )
    parser.add_argument(
        "--since",
        type=str,
        default=None,
        help="optional YYYY-MM-DD UTC cutoff: only include replays uploaded on or after this date",
    )
    parser.add_argument(
        "--ots-pool-dir",
        type=Path,
        default=DEFAULT_OTS_POOL_DIR,
        help="optional directory of validated .packed.txt OTS teams to blend for silent items",
    )
    parser.add_argument(
        "--chaos-json",
        type=Path,
        default=DEFAULT_CHAOS_JSON,
        help="optional Smogon chaos stats JSON to blend for silent items/abilities",
    )
    parser.add_argument(
        "--no-blend-sheets",
        action="store_true",
        help="disable blending OTS pool and chaos stats (replays only)",
    )
    parser.add_argument(
        "--fallback-priors",
        type=Path,
        default=None,
        help="optional prior JSON whose species entries fill in any species unseen in the current replay corpus",
    )
    return parser.parse_args()


def _parse_since_timestamp(raw: str | None) -> float:
    if not raw:
        return 0.0
    from datetime import datetime, timezone

    return datetime.strptime(raw, "%Y-%m-%d").replace(tzinfo=timezone.utc).timestamp()


def _select_replay_files(replays_dir: Path, min_rating: int, since_ts: float) -> list[Path]:
    index_path = replays_dir / "index.jsonl"
    if index_path.is_file() and since_ts > 0.0:
        selected: list[Path] = []
        for line in index_path.read_text().splitlines():
            if not line.strip():
                continue
            try:
                entry = json.loads(line)
            except json.JSONDecodeError:
                continue
            rating = entry.get("rating")
            uploaded = entry.get("uploadtime") or 0
            rid = entry.get("id")
            if rid and rating is not None and rating >= min_rating and uploaded >= since_ts:
                p = replays_dir / f"{rid}.json"
                if p.is_file():
                    selected.append(p)
        return sorted(selected)
    return sorted(replays_dir.glob("*.json"))


def main() -> int:
    args = parse_args()
    if not args.replays_dir.exists():
        print(f"{args.replays_dir} does not exist", file=sys.stderr)
        return 1

    since_ts = _parse_since_timestamp(args.since)
    files = _select_replay_files(args.replays_dir, args.min_rating, since_ts)
    legal_items = load_items()
    moves_db = load_moves()

    move_counts: dict[str, Counter] = defaultdict(Counter)
    item_counts: dict[str, Counter] = defaultdict(Counter)
    ability_counts: dict[str, Counter] = defaultdict(Counter)
    appearance_counts: Counter = Counter()
    configuration_counts: dict[str, Counter] = defaultdict(Counter)

    generated_from = 0
    ratings_seen: list[int] = []

    for path in files:
        try:
            payload = json.loads(path.read_text())
        except (json.JSONDecodeError, OSError):
            continue
        rating = payload.get("rating")
        if rating is None or rating < args.min_rating:
            continue
        if since_ts > 0.0 and (payload.get("uploadtime") or 0) < since_ts:
            continue
        log = payload.get("log")
        if not isinstance(log, str) or not log:
            continue

        result = parse_replay(payload.get("id", path.stem), rating, log)
        if not result.ok:
            continue

        generated_from += 1
        ratings_seen.append(rating)
        _aggregate_replay(
            result.records,
            move_counts,
            item_counts,
            ability_counts,
            appearance_counts,
            configuration_counts,
            raw_log=log,
            legal_items=legal_items,
        )

    if args.no_blend_sheets:
        ots_items, ots_abilities, ots_configs, ots_team_count = {}, {}, {}, 0
        chaos_items, chaos_abilities = {}, {}
    else:
        ots_items, ots_abilities, ots_configs, ots_team_count = _load_ots_pool_priors(
            args.ots_pool_dir, legal_items
        )
        chaos_items, chaos_abilities = _load_chaos_priors(args.chaos_json, legal_items)

    chaos_same_format = bool(args.chaos_json and FORMAT_ID in args.chaos_json.name)
    chaos_prior_strength = 8.0 if chaos_same_format else 4.0

    species_out: dict[str, dict[str, object]] = {}
    for species_id, appearances in appearance_counts.items():
        merged_items = (
            dict(item_counts.get(species_id, {}))
            if args.no_blend_sheets
            else _blend_counts(
                species_id,
                appearances,
                item_counts.get(species_id, Counter()),
                ots_items.get(species_id, Counter()),
                chaos_items.get(species_id, {}),
                chaos_prior_strength=chaos_prior_strength,
                scale_replay_by_reveal_rate=True,
            )
        )
        merged_abilities = (
            dict(ability_counts.get(species_id, {}))
            if args.no_blend_sheets
            else _blend_counts(
                species_id,
                appearances,
                ability_counts.get(species_id, Counter()),
                ots_abilities.get(species_id, Counter()),
                chaos_abilities.get(species_id, {}),
                chaos_prior_strength=chaos_prior_strength,
                scale_replay_by_reveal_rate=True,
            )
        )
        raw_cfgs = configuration_counts.get(species_id, Counter())
        if not args.no_blend_sheets and merged_items:
            cfg_counter = _rebalance_configurations(
                raw_cfgs,
                ots_configs.get(species_id, Counter()),
                merged_items,
                appearances,
                moves_db,
            )
        else:
            cfg_counter = Counter(raw_cfgs)

        species_out[species_id] = {
            "appearances": appearances,
            "moves": dict(move_counts.get(species_id, {})),
            "items": merged_items,
            "abilities": merged_abilities,
            "configurations": [
                {
                    "moves": list(key[0]),
                    "item": key[1] or None,
                    "ability": key[2] or None,
                    "count": count,
                }
                for key, count in sorted(
                    cfg_counter.items(),
                    key=lambda entry: (-entry[1], entry[0]),
                )[:MAX_JOINT_CONFIGURATIONS_PER_SPECIES]
            ],
        }

    fallback_used = 0
    if args.fallback_priors is not None and args.fallback_priors.is_file():
        fb_payload = json.loads(args.fallback_priors.read_text())
        fb_species = fb_payload.get("species") or {}
        if isinstance(fb_species, dict):
            for sp_id, sp_entry in fb_species.items():
                if sp_id not in species_out and isinstance(sp_entry, dict):
                    species_out[sp_id] = sp_entry
                    fallback_used += 1

    output = {
        "meta": {
            "corpus_size": len(files),
            "generated_from_replays": generated_from,
            "min_rating": args.min_rating,
            "min_rating_found": min(ratings_seen) if ratings_seen else None,
            "since": args.since,
            "ots_teams_blended": ots_team_count,
            "chaos_source": (
                args.chaos_json.name
                if (not args.no_blend_sheets and args.chaos_json and args.chaos_json.is_file())
                else None
            ),
            "fallback_priors": (
                args.fallback_priors.name
                if (args.fallback_priors is not None and args.fallback_priors.is_file())
                else None
            ),
            "fallback_species_count": fallback_used,
        },
        "species": species_out,
    }

    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(output, indent=2, sort_keys=True))

    print(f"wrote {len(species_out)} species to {args.out}")
    print(
        f"corpus_size={len(files)} generated_from_replays={generated_from} "
        f"min_rating={args.min_rating} min_rating_found={output['meta']['min_rating_found']} "
        f"ots_teams_blended={ots_team_count}"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
