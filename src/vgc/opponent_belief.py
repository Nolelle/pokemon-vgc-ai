"""Fog-safe probability estimates for the opponent's still-hidden set details.

The simulator knows both teams, but a real player does not.  This module deliberately
accepts only the player's parsed battle view, public replay-derived priors, and facts
recorded in :mod:`vgc.battle_memory`.  It never reads the simulator's private side.

Each possible Stat Point spread/nature starts with its corpus usage weight.  Visible
move order and damage then reweight those possibilities.  A mismatch is kept at a
small probability instead of being deleted because speed ties, critical hits, and
mechanics not covered by the local calculator can make one observation noisy.
"""

from __future__ import annotations

import math
from dataclasses import dataclass, field
from functools import lru_cache
from typing import Any

from vgc.battle_memory import BattleMemory
from vgc.damage import FieldState, PokemonState, damage_range, to_id
from vgc.data import load_moves, load_species
from vgc.evaluator import field_effective_speed
from vgc.mechanics_state import _mega_forme_id
from vgc.models import PolicyConfig
from vgc.sets import normalize_item, normalize_status, set_priors_for, usage_spreads_for
from vgc.stats import (
    STAT_IDS,
    calculate_stats,
)

MAX_SPREAD_HYPOTHESES = 3
MAX_SET_HYPOTHESES = 3
_EVIDENCE_MISMATCH_WEIGHT = 0.05
_DAMAGE_TOLERANCE_PERCENT = 2.0


@dataclass(frozen=True)
class SpreadHypothesis:
    sp: dict[str, int]
    nature: str
    probability: float

    def stats(self, species_id: str) -> dict[str, int]:
        return calculate_stats(species_id, self.sp, self.nature)


@dataclass(frozen=True)
class OpponentSetHypothesis:
    """One move/item/ability combination observed together in prior public data."""

    moves: tuple[str, ...]
    item: str | None
    ability: str | None
    probability: float
    source: str = "public_replay_configuration_v1"


@dataclass(frozen=True)
class PokemonBelief:
    species_id: str
    hypotheses: tuple[SpreadHypothesis, ...]
    set_hypotheses: tuple[OpponentSetHypothesis, ...] = ()
    move_probabilities: dict[str, float] = field(default_factory=dict)
    item_probabilities: dict[str, float] = field(default_factory=dict)
    ability_probabilities: dict[str, float] = field(default_factory=dict)
    revealed_moves: tuple[str, ...] = ()
    known_item: str | None = None
    known_ability: str | None = None
    appeared: bool = False
    active: bool = False
    hp_fraction: float = 1.0
    fainted: bool = False

    @property
    def speed_min(self) -> float:
        return float(min(h.stats(self.species_id)["spe"] for h in self.hypotheses))

    @property
    def speed_max(self) -> float:
        return float(max(h.stats(self.species_id)["spe"] for h in self.hypotheses))

    @property
    def speed_mean(self) -> float:
        return float(
            sum(
                h.probability * h.stats(self.species_id)["spe"] for h in self.hypotheses
            )
        )

    @property
    def spread_entropy(self) -> float:
        if len(self.hypotheses) <= 1:
            return 0.0
        entropy = -sum(
            h.probability * math.log(max(h.probability, 1e-12)) for h in self.hypotheses
        )
        return float(entropy / math.log(len(self.hypotheses)))

    def move_probability(self, move_id: str) -> float:
        return float(self.move_probabilities.get(to_id(move_id), 0.0))


def _estimated_field(probabilities: dict[str, float]) -> dict[str, object]:
    """Trace-safe label for one hidden categorical field."""

    ranked = sorted(probabilities.items(), key=lambda entry: (-entry[1], entry[0]))
    if not ranked:
        return {"status": "unknown", "possibilities": []}
    return {
        "status": "estimated",
        "possibilities": [
            {"value": value, "probability": round(float(probability), 6)}
            for value, probability in ranked[:4]
        ],
    }


def _public_attr(battle, name: str, default=None):
    """Read a public battle property without letting an incomplete request break tracing."""

    try:
        return getattr(battle, name, default)
    except (AttributeError, ValueError):
        return default


def information_boundary_summary(
    battle,
    memory: BattleMemory,
    config: PolicyConfig | None = None,
) -> dict[str, object]:
    """Human-auditable known/estimated/unknown labels for one public observation.

    This deliberately reads through :func:`build_opponent_beliefs`, the same fog-safe
    path used by the learned input and live mirror. It never inspects a simulator root or
    any private opponent-team attribute.
    """

    config = config or PolicyConfig()
    own_entries = list(_public_attr(battle, "teambuilder_team") or [])[:6]
    own_sets = [
        {
            "species": to_id(getattr(entry, "species", None) or entry.nickname),
            "moves": [to_id(move) for move in (getattr(entry, "moves", None) or [])],
            "item": to_id(getattr(entry, "item", None)),
            "ability": to_id(getattr(entry, "ability", None)),
            "nature": str(getattr(entry, "nature", None) or "serious").lower(),
            "stat_points": dict(
                zip(STAT_IDS, getattr(entry, "evs", None) or [0] * 6, strict=True)
            ),
        }
        for entry in own_entries
    ]
    opponents = []
    for belief in build_opponent_beliefs(battle, memory, config):
        revealed_moves = set(belief.revealed_moves)
        estimated_moves = {
            move_id: probability
            for move_id, probability in belief.move_probabilities.items()
            if move_id not in revealed_moves
        }
        item = (
            {"status": "known", "value": to_id(belief.known_item)}
            if belief.known_item
            else _estimated_field(belief.item_probabilities)
        )
        ability = (
            {"status": "known", "value": to_id(belief.known_ability)}
            if belief.known_ability
            else _estimated_field(belief.ability_probabilities)
        )
        opponents.append(
            {
                "species": {"status": "known", "value": belief.species_id},
                "brought": {
                    "status": "known" if belief.appeared else "unknown",
                    "value": True if belief.appeared else None,
                },
                "moves": {
                    "known": sorted(revealed_moves),
                    "estimated": _estimated_field(estimated_moves),
                    "unknown_slots": max(0, 4 - len(revealed_moves)),
                },
                "item": item,
                "ability": ability,
                "spread_and_nature": {
                    "status": "estimated",
                    "possibilities": [
                        {
                            "stat_points": hypothesis.sp,
                            "nature": hypothesis.nature,
                            "probability": round(float(hypothesis.probability), 6),
                        }
                        for hypothesis in belief.hypotheses
                    ],
                },
                "coherent_set_configurations": {
                    "status": "estimated" if belief.set_hypotheses else "unknown",
                    "possibilities": [
                        {
                            "moves": list(entry.moves),
                            "item": entry.item,
                            "ability": entry.ability,
                            "probability": round(float(entry.probability), 6),
                            "source": entry.source,
                        }
                        for entry in belief.set_hypotheses
                    ],
                },
                "current_state": {
                    "status": "known" if belief.appeared else "unknown",
                },
            }
        )
    return {
        "contract": "own_exact_opponent_public_beliefs_v1",
        "opponent_sheet_policy": (
            "accept" if config.accept_open_team_sheet else "reject"
        ),
        "own_team": {
            "status": "known",
            "set_count": len(own_entries),
            "sets": own_sets,
            "fields": [
                "species",
                "moves",
                "item",
                "ability",
                "nature",
                "stat_points",
            ],
        },
        "opponent": opponents,
        "opponent_next_action": {"status": "unknown"},
        "opponent_selected_four": {"status": "unknown_until_revealed"},
        "future_random_outcomes": {"status": "unknown", "handling": "showdown_branches"},
        "private_effect_durations": {"status": "estimated", "handling": "weighted_branches"},
    }


@lru_cache(maxsize=1)
def _mega_forme_map() -> dict[tuple[str, str], str]:
    """Map ``(base_species_id, required_item_id)`` -> Mega forme ID from species data."""
    mapping: dict[tuple[str, str], str] = {}
    for forme_id, entry in load_species().items():
        if not isinstance(entry, dict):
            continue
        base = to_id(entry.get("baseSpecies"))
        req = to_id(entry.get("requiredItem"))
        forme = str(entry.get("forme") or "")
        if base and req and forme.startswith("Mega"):
            mapping[(base, req)] = forme_id
    return mapping


def _mega_forme_for_item(species_id: str, item_id: str | None) -> str | None:
    if not species_id or not item_id:
        return None
    return _mega_forme_map().get((to_id(species_id), to_id(item_id)))


def _normalize_hypotheses(
    entries: list[tuple[dict[str, int], str, float]],
) -> list[SpreadHypothesis]:
    total = sum(max(0.0, weight) for _sp, _nature, weight in entries)
    if total <= 0.0:
        total = float(len(entries))
        entries = [(sp, nature, 1.0) for sp, nature, _weight in entries]
    return [
        SpreadHypothesis(sp=dict(sp), nature=str(nature).lower(), probability=weight / total)
        for sp, nature, weight in entries
    ]


def _initial_hypotheses(
    species_id: str,
    usage: dict[str, list[dict[str, Any]]],
    *,
    honest_fallback: bool = True,
    limit: int = MAX_SPREAD_HYPOTHESES,
) -> list[SpreadHypothesis]:
    rows = sorted(
        usage.get(species_id) or [],
        key=lambda entry: float(entry.get("weight", 0.0)),
        reverse=True,
    )[:limit]
    if rows:
        entries = [
            (dict(row.get("sp") or {}), str(row.get("nature") or "serious"), float(row.get("weight", 0.0)))
            for row in rows
        ]
    elif honest_fallback:
        from vgc.sets import fallback_spread_hypotheses

        entries = [
            (dict(sp), nature, weight)
            for sp, nature, weight in fallback_spread_hypotheses(species_id)[:limit]
        ]
    else:
        from vgc.stats import default_opponent_nature, default_opponent_spread

        try:
            entries = [(default_opponent_spread(species_id), default_opponent_nature(species_id), 1.0)]
        except KeyError:
            # Species absent from the exported data (the unknown-species case):
            # never crash belief building; use the fallback mode as the single
            # legacy-style certain guess.
            from vgc.sets import fallback_spread_hypotheses

            sp, nature, _weight = fallback_spread_hypotheses(species_id)[0]
            entries = [(dict(sp), nature, 1.0)]
    return _normalize_hypotheses(entries)


def _spread_candidates_for_species(
    species_id: str,
    usage: dict[str, list[dict[str, Any]]],
    *,
    resolved_mega: str | None = None,
    honest_fallback: bool = True,
    limit: int = MAX_SPREAD_HYPOTHESES,
) -> list[SpreadHypothesis]:
    """Select spread hypotheses for a species, switching to Mega-forme spreads when known."""
    if resolved_mega and (usage.get(resolved_mega) or []):
        return _initial_hypotheses(
            resolved_mega, usage, honest_fallback=honest_fallback, limit=limit
        )
    return _initial_hypotheses(
        species_id, usage, honest_fallback=honest_fallback, limit=limit
    )


def _explains_damage(result: Any, observed_percent: float, at_least: bool) -> bool:
    """Whether a calculated damage range fits a hit; ``at_least`` marks a hit cut short."""
    if observed_percent > result.max_percent + _DAMAGE_TOLERANCE_PERCENT:
        return False
    return at_least or observed_percent >= result.min_percent - _DAMAGE_TOLERANCE_PERCENT


def _physics_evidence_weight(
    species_id: str,
    hypothesis: SpreadHypothesis,
    memory: BattleMemory,
    *,
    status: str | None,
    item: str | None,
    ability: str | None,
    use_defensive_evidence: bool = True,
) -> float:
    evidence_weight = 1.0
    speed_evidence = [
        observation
        for observation in memory.speed_observations
        if observation.opponent_species == species_id
    ]
    damage_evidence = [
        observation
        for observation in memory.damage_observations
        if observation.opponent_species == species_id
    ]
    defensive_evidence = (
        [
            observation
            for observation in getattr(memory, "defensive_damage_observations", [])
            if observation.opponent_species == species_id
        ]
        if use_defensive_evidence
        else []
    )
    for observation in speed_evidence:
        eval_species = getattr(observation, "opponent_forme", None) or species_id
        state = PokemonState(
            species_id=eval_species,
            sp_spread=hypothesis.sp,
            nature=hypothesis.nature,
            status=observation.status or status,
            item=item or observation.item,
            ability=ability or observation.ability,
        )
        speed = field_effective_speed(
            state,
            weather=observation.weather,
            tailwind=observation.tailwind,
        )
        matches = (
            speed >= observation.threshold
            if observation.relation == "at_least"
            else speed <= observation.threshold
        )
        if not matches:
            evidence_weight *= _EVIDENCE_MISMATCH_WEIGHT

    for observation in damage_evidence:
        if observation.crit:
            continue
        eval_species = getattr(observation, "opponent_forme", None) or species_id
        attacker = PokemonState(
            species_id=eval_species,
            sp_spread=hypothesis.sp,
            nature=hypothesis.nature,
            item=item or observation.item,
            ability=ability or observation.ability,
        )
        result = damage_range(
            attacker,
            observation.target_state,
            observation.move_id,
            FieldState(
                weather=observation.weather,
                terrain=observation.terrain,
                screens=observation.screens,
                is_doubles=True,
                num_targets=observation.num_targets,
            ),
        )
        if not result.breakdown.get("move_supported", False):
            continue
        observed_percent = observation.damage_fraction * 100.0
        matches = _explains_damage(result, observed_percent, observation.at_least)
        if not matches:
            evidence_weight *= _EVIDENCE_MISMATCH_WEIGHT

    for observation in defensive_evidence:
        if observation.crit:
            continue
        eval_species = getattr(observation, "opponent_forme", None) or species_id
        defender = PokemonState(
            species_id=eval_species,
            sp_spread=hypothesis.sp,
            nature=hypothesis.nature,
            boosts=dict(getattr(observation, "boosts", {}) or {}),
            status=getattr(observation, "status", None) or status,
            item=item or observation.item,
            ability=ability or observation.ability,
        )
        hp_before = float(getattr(observation, "hp_fraction_before", 1.0) or 1.0)
        if hp_before < 1.0:
            defender.current_hp = round(defender.max_hp() * hp_before)
        result = damage_range(
            observation.attacker_state,
            defender,
            observation.move_id,
            FieldState(
                weather=observation.weather,
                terrain=observation.terrain,
                screens=observation.screens,
                is_doubles=True,
                num_targets=observation.num_targets,
            ),
        )
        if not result.breakdown.get("move_supported", False):
            continue
        observed_percent = observation.damage_fraction * 100.0
        matches = _explains_damage(result, observed_percent, observation.at_least)
        if not matches:
            evidence_weight *= _EVIDENCE_MISMATCH_WEIGHT
    return evidence_weight


def _reweight(
    species_id: str,
    hypotheses: list[SpreadHypothesis],
    memory: BattleMemory,
    *,
    status: str | None,
    item: str | None,
    ability: str | None,
    use_defensive_evidence: bool = True,
) -> tuple[SpreadHypothesis, ...]:
    weighted: list[tuple[dict[str, int], str, float]] = []
    for hypothesis in hypotheses:
        evidence_weight = _physics_evidence_weight(
            species_id,
            hypothesis,
            memory,
            status=status,
            item=item,
            ability=ability,
            use_defensive_evidence=use_defensive_evidence,
        )
        weighted.append(
            (hypothesis.sp, hypothesis.nature, hypothesis.probability * evidence_weight)
        )
    return tuple(_normalize_hypotheses(weighted))


def _frequency_probabilities(
    entry: dict[str, Any] | None, key: str, *, known: str | None = None
) -> dict[str, float]:
    if known:
        return {known: 1.0}
    if not entry:
        return {}
    appearances = max(1, int(entry.get("appearances", 0) or 0))
    counts = entry.get(key) or {}
    return {
        to_id(value): min(1.0, max(0.0, float(count) / appearances))
        for value, count in counts.items()
        if to_id(value)
    }


_UNBURDEN_ITEMS = frozenset(
    {"psychicseed", "grassyseed", "electricseed", "mistyseed", "whiteherb", "focussash"}
)
_CHOICE_ITEM_SET = frozenset({"choiceband", "choicespecs", "choicescarf"})


def _item_negative_evidence_weight(
    species_id: str,
    item_id: str | None,
    ability_id: str | None,
    revealed_moves: set[str],
    memory: BattleMemory | None,
    moves_db: dict[str, Any],
) -> float:
    """Soft-penalize item hypotheses contradicted by public battle events."""
    if not item_id or memory is None:
        return 1.0
    weight = 1.0
    ab = to_id(ability_id) or ""
    if (
        item_id == "lifeorb"
        and species_id in getattr(memory, "opponent_no_lifeorb_recoil", ())
        and ab not in {"magicguard", "sheerforce"}
    ):
        weight *= _EVIDENCE_MISMATCH_WEIGHT
    if item_id in _CHOICE_ITEM_SET and species_id in getattr(memory, "opponent_multi_move_stint", ()):
        weight *= _EVIDENCE_MISMATCH_WEIGHT
    if item_id == "assaultvest" and any(
        (moves_db.get(mv) or {}).get("category") == "Status" for mv in revealed_moves
    ):
        weight *= _EVIDENCE_MISMATCH_WEIGHT
    if item_id == "leftovers" and species_id in getattr(memory, "opponent_no_leftovers_upkeep", ()):
        weight *= _EVIDENCE_MISMATCH_WEIGHT
    if item_id == "sitrusberry" and species_id in getattr(
        memory, "opponent_survived_half_hp_no_berry", ()
    ):
        weight *= _EVIDENCE_MISMATCH_WEIGHT
    return weight


def _has_live_evidence(
    species_id: str | None,
    memory: BattleMemory | None,
    revealed_moves: set[str],
    moves_db: dict[str, Any],
    use_defensive_evidence: bool,
) -> bool:
    if not species_id or memory is None:
        return False
    if any(obs.opponent_species == species_id for obs in memory.speed_observations):
        return True
    if any(obs.opponent_species == species_id for obs in memory.damage_observations):
        return True
    if use_defensive_evidence and any(
        obs.opponent_species == species_id
        for obs in getattr(memory, "defensive_damage_observations", ())
    ):
        return True
    if (
        species_id in getattr(memory, "opponent_no_lifeorb_recoil", ())
        or species_id in getattr(memory, "opponent_multi_move_stint", ())
        or species_id in getattr(memory, "opponent_no_leftovers_upkeep", ())
        or species_id in getattr(memory, "opponent_survived_half_hp_no_berry", ())
    ):
        return True
    return any((moves_db.get(mv) or {}).get("category") == "Status" for mv in revealed_moves)


def _set_hypotheses(
    entry: dict[str, Any] | None,
    *,
    revealed_moves: set[str],
    known_item: str | None,
    known_ability: str | None,
    species_id: str | None = None,
    memory: BattleMemory | None = None,
    spread_hypotheses: tuple[SpreadHypothesis, ...] | list[SpreadHypothesis] | None = None,
    status: str | None = None,
    use_defensive_evidence: bool = True,
) -> tuple[OpponentSetHypothesis, ...]:
    """Compatible joint public-replay configurations, reweighted by live evidence and diversified."""

    entry = entry or {}
    moves_db = load_moves()
    move_counts_raw = entry.get("moves") or {}
    move_counts = {to_id(k): float(v) for k, v in move_counts_raw.items() if to_id(k)}
    item_counts_raw = entry.get("items") or {}
    item_counts = {to_id(k): float(v) for k, v in item_counts_raw.items() if to_id(k)}
    ranked_moves = [
        move_id
        for move_id, _count in sorted(move_counts.items(), key=lambda row: (-row[1], row[0]))
    ]
    ranked_items = [
        item_id
        for item_id, _count in sorted(item_counts.items(), key=lambda row: (-row[1], row[0]))
    ]
    ranked_abilities = [
        to_id(ability_id)
        for ability_id, _count in sorted(
            (entry.get("abilities") or {}).items(), key=lambda row: (-row[1], row[0])
        )
        if to_id(ability_id)
    ]
    default_item = known_item or next(iter(ranked_items), None)
    default_ability = known_ability or next(iter(ranked_abilities), None)

    candidates: list[tuple[tuple[str, ...], str | None, str | None, float, str]] = []
    for row in entry.get("configurations") or []:
        row_moves = {to_id(move_id) for move_id in row.get("moves") or [] if to_id(move_id)}
        row_item = to_id(row.get("item")) or None
        row_ability = to_id(row.get("ability")) or None
        if revealed_moves - row_moves and len(row_moves) >= 4:
            continue
        if known_item and row_item and known_item != row_item:
            continue
        if known_ability and row_ability and known_ability != row_ability:
            continue
        moves = list(sorted(revealed_moves | row_moves))
        moves.extend(move for move in ranked_moves if move not in moves)
        candidates.append(
            (
                tuple(sorted(moves[:4])),
                known_item or row_item or default_item,
                known_ability or row_ability or default_ability,
                max(0.0, float(row.get("count", 0.0))),
                "public_replay_configuration_v1",
            )
        )
    if not candidates:
        moves = list(sorted(revealed_moves))
        moves.extend(move for move in ranked_moves if move not in moves)
        candidates = [
            (
                tuple(sorted(moves[:4])),
                default_item,
                default_ability,
                1.0,
                "public_replay_marginal_fallback_v1",
            )
        ]

    merged: dict[tuple[tuple[str, ...], str | None, str | None], tuple[float, str]] = {}
    for moves, item, ability, weight, source in candidates:
        key = (moves, item, ability)
        old_weight, old_source = merged.get(key, (0.0, source))
        merged[key] = (old_weight + weight, old_source)

    # Ensure any plausible marginal item in `entry["items"]` (>= 1%) has a representative
    # candidate before evidence reweighting, so Turn-1 Scarf/Vest clues can elevate it.
    item_total = sum(item_counts.values())
    if known_item is None and item_total > 0.0 and len(ranked_items) >= 2:
        represented_items = {k[1] for k in merged}
        merged_total = max(1.0, sum(w for w, _ in merged.values()))
        rep_moves = max(merged.items(), key=lambda r: r[1][0])[0][0]
        for it in ranked_items:
            if it not in represented_items and (item_counts[it] / item_total) >= 0.01:
                compat_ab = known_ability or (
                    "unburden"
                    if it in _UNBURDEN_ITEMS and "unburden" in ranked_abilities
                    else default_ability
                )
                rep_w = merged_total * (item_counts[it] / item_total)
                merged[(rep_moves, it, compat_ab)] = (rep_w, "public_replay_item_diversity_v1")

    live_evidence = _has_live_evidence(
        species_id, memory, revealed_moves, moves_db, use_defensive_evidence
    )
    if live_evidence and species_id and memory is not None:
        reweighted: dict[tuple[tuple[str, ...], str | None, str | None], tuple[float, str]] = {}
        for key, (prior_w, src) in merged.items():
            _moves, c_item, c_ab = key
            neg_w = _item_negative_evidence_weight(
                species_id, c_item, c_ab, revealed_moves, memory, moves_db
            )
            if spread_hypotheses:
                phys_w = sum(
                    h.probability
                    * _physics_evidence_weight(
                        species_id,
                        h,
                        memory,
                        status=status,
                        item=known_item or c_item,
                        ability=known_ability or c_ab,
                        use_defensive_evidence=use_defensive_evidence,
                    )
                    for h in spread_hypotheses
                )
            else:
                phys_w = 1.0
            reweighted[key] = (prior_w * neg_w * phys_w, src)
        merged = reweighted

    ranked_all = sorted(merged.items(), key=lambda row: (-row[1][0], str(row[0])))

    selected: list[tuple[tuple[tuple[str, ...], str | None, str | None], tuple[float, str]]] = [
        ranked_all[0]
    ]
    selected_keys = {ranked_all[0][0]}
    seen_move_sets = {ranked_all[0][0][0]}
    seen_items = {ranked_all[0][0][1]}
    top_weight = max(1e-12, ranked_all[0][1][0])

    # Prioritize distinct items before move-only variants so 4th-move clones never crowd out Scarf/Specs.
    if known_item is None:
        for row in ranked_all[1:]:
            if len(selected) >= MAX_SET_HYPOTHESES:
                break
            key, (weight, _src) = row
            if weight < 0.05 * top_weight:
                continue
            if key[1] not in seen_items and key not in selected_keys:
                selected.append(row)
                selected_keys.add(key)
                seen_move_sets.add(key[0])
                seen_items.add(key[1])

    for row in ranked_all[1:]:
        if len(selected) >= MAX_SET_HYPOTHESES:
            break
        key, (weight, _src) = row
        if weight < 0.05 * top_weight:
            continue
        if key[0] not in seen_move_sets and key not in selected_keys:
            selected.append(row)
            selected_keys.add(key)
            seen_move_sets.add(key[0])
            seen_items.add(key[1])

    for row in ranked_all[1:]:
        if len(selected) >= MAX_SET_HYPOTHESES:
            break
        if row[0] not in selected_keys:
            selected.append(row)
            selected_keys.add(row[0])
            seen_move_sets.add(row[0][0])
            seen_items.add(row[0][1])

    def _duplicate_item_slot() -> int | None:
        item_freq: dict[str | None, int] = {}
        for k, _ in selected:
            item_freq[k[1]] = item_freq.get(k[1], 0) + 1
        for idx in range(len(selected) - 1, 0, -1):
            if item_freq.get(selected[idx][0][1], 0) >= 2:
                return idx
        return None

    def _replace_or_append(
        new_row: tuple[tuple[tuple[str, ...], str | None, str | None], tuple[float, str]],
        *,
        never_evict_unique_item: bool = False,
    ) -> None:
        if new_row[0] in selected_keys:
            return
        if len(selected) < MAX_SET_HYPOTHESES:
            selected.append(new_row)
            selected_keys.add(new_row[0])
            return
        dup_idx = _duplicate_item_slot()
        if dup_idx is not None:
            replace_idx = dup_idx
        elif never_evict_unique_item:
            return
        else:
            replace_idx = len(selected) - 1
        selected_keys.discard(selected[replace_idx][0])
        selected[replace_idx] = new_row
        selected_keys.add(new_row[0])

    # Ensure high-impact #5..#8 coverage moves (e.g. Draco Meteor) appear without evicting unique items.
    if len(revealed_moves) < 4 and move_counts:
        max_move_count = max(move_counts.values())
        covered_moves = set().union(*(k[0] for k, _ in selected))
        uncovered = [
            mv
            for mv in ranked_moves[:8]
            if mv not in covered_moves and (move_counts[mv] / max_move_count) >= 0.025
        ]
        if uncovered:
            cov_mv = max(
                uncovered,
                key=lambda mv: (
                    int((moves_db.get(mv) or {}).get("basePower") or 0) >= 100,
                    move_counts[mv],
                ),
            )
            base_moves = list(selected[0][0][0])
            unrevealed_base = [mv for mv in base_moves if mv not in revealed_moves]
            if unrevealed_base:
                drop_mv = min(unrevealed_base, key=lambda mv: (move_counts.get(mv, 0.0), mv))
                cov_moves = tuple(sorted([*(m for m in base_moves if m != drop_mv), cov_mv]))
                rel_freq = move_counts[cov_mv] / max_move_count
                cov_w = top_weight * max(0.08, min(0.25, rel_freq * 2.0))
                cov_key = (cov_moves, selected[0][0][1], selected[0][0][2])
                _replace_or_append(
                    (cov_key, (cov_w, "public_replay_coverage_diversity_v1")),
                    never_evict_unique_item=True,
                )

    ranked = sorted(selected, key=lambda row: (-row[1][0], str(row[0])))[:MAX_SET_HYPOTHESES]
    raw_total = sum(weight for _key, (weight, _source) in ranked)
    equal_weight = raw_total <= 0.0
    total = float(len(ranked)) if equal_weight else raw_total
    return tuple(
        OpponentSetHypothesis(
            moves=key[0],
            item=key[1],
            ability=key[2],
            probability=((1.0 if equal_weight else weight) / total if total else 1.0),
            source=source,
        )
        for key, (weight, source) in ranked
    )


def _preview_species(battle) -> list[str]:
    preview = list(_public_attr(battle, "teampreview_opponent_team") or [])
    species = [to_id(getattr(mon, "species", None)) for mon in preview]
    appeared = [
        to_id(getattr(mon, "species", None))
        for mon in (_public_attr(battle, "opponent_team") or {}).values()
    ]
    for species_id in appeared:
        if species_id and species_id not in species:
            species.append(species_id)
    return [species_id for species_id in species if species_id][:6]


def build_opponent_beliefs(
    battle,
    memory: BattleMemory,
    config: PolicyConfig | None = None,
    *,
    usage: dict[str, list[dict[str, Any]]] | None = None,
    set_priors: dict[str, Any] | None = None,
) -> list[PokemonBelief]:
    """Return one probability estimate per visible opponent preview species."""

    config = config or PolicyConfig()
    usage = usage_spreads_for(config) if usage is None else usage
    set_priors = set_priors_for(config) if set_priors is None else set_priors
    observed_by_species = {
        to_id(getattr(mon, "species", None)): mon
        for mon in (_public_attr(battle, "opponent_team") or {}).values()
    }
    active_species = {
        to_id(getattr(mon, "species", None))
        for mon in (_public_attr(battle, "opponent_active_pokemon") or [])
        if mon is not None and not getattr(mon, "fainted", False)
    }
    beliefs: list[PokemonBelief] = []
    for species_id in _preview_species(battle):
        pokemon = observed_by_species.get(species_id)
        revealed_moves = set(memory.opponent_moves.get(species_id, {}))
        if pokemon is not None:
            revealed_moves.update(
                move_id
                for move_id in (to_id(raw) for raw in (getattr(pokemon, "moves", {}) or {}))
                if move_id
            )
        known_item = memory.opponent_items.get(species_id)
        known_ability = memory.opponent_abilities.get(species_id)
        observed_mega = memory.mega_forme(memory.opponent_role, species_id) if memory is not None else None
        status = None
        if pokemon is not None:
            known_item = known_item or normalize_item(getattr(pokemon, "item", None))
            mega_forme = observed_mega or _mega_forme_id(
                to_id(getattr(pokemon, "species", None)),
                to_id(getattr(pokemon, "forme_change_ability", None)) or None,
            )
            if mega_forme and not observed_mega:
                observed_mega = mega_forme
            if not known_item and mega_forme:
                known_item = to_id((load_species().get(mega_forme) or {}).get("requiredItem")) or None
            known_ability = known_ability or to_id(getattr(pokemon, "ability", None)) or None
            status = normalize_status(getattr(pokemon, "status", None))

        resolved_mega = observed_mega or _mega_forme_for_item(species_id, known_item)
        prior_entry = (set_priors.get("species") or {}).get(species_id) if set_priors else None
        move_probabilities = _frequency_probabilities(prior_entry, "moves")
        move_probabilities.update({move_id: 1.0 for move_id in revealed_moves})
        moves_db = load_moves()
        has_live = _has_live_evidence(
            species_id, memory, revealed_moves, moves_db, config.use_defensive_damage_evidence
        )
        initial_spreads = _spread_candidates_for_species(
            species_id,
            usage,
            resolved_mega=resolved_mega,
            honest_fallback=config.use_fallback_spread_hypotheses,
            limit=6 if has_live else MAX_SPREAD_HYPOTHESES,
        )
        set_hyps = _set_hypotheses(
            prior_entry,
            revealed_moves=revealed_moves,
            known_item=known_item,
            known_ability=known_ability,
            species_id=species_id,
            memory=memory,
            spread_hypotheses=initial_spreads,
            status=status,
            use_defensive_evidence=config.use_defensive_damage_evidence,
        )
        if known_item is None and set_hyps and has_live:
            reweighted_spreads = _normalize_hypotheses(
                [
                    (
                        h.sp,
                        h.nature,
                        h.probability
                        * sum(
                            sh.probability
                            * _physics_evidence_weight(
                                species_id,
                                h,
                                memory,
                                status=status,
                                item=sh.item,
                                ability=known_ability or sh.ability,
                                use_defensive_evidence=config.use_defensive_damage_evidence,
                            )
                            for sh in set_hyps
                        ),
                    )
                    for h in initial_spreads
                ]
            )
            top_spreads = sorted(reweighted_spreads, key=lambda h: -h.probability)[:MAX_SPREAD_HYPOTHESES]
            hypotheses = tuple(
                _normalize_hypotheses([(h.sp, h.nature, h.probability) for h in top_spreads])
            )
            raw_item_counts = (prior_entry or {}).get("items") or {}
            if raw_item_counts:
                post_items: dict[str, float] = {}
                for raw_it, cnt in raw_item_counts.items():
                    it_id = to_id(raw_it)
                    if not it_id or float(cnt) <= 0.0:
                        continue
                    neg_w = _item_negative_evidence_weight(
                        species_id, it_id, known_ability, revealed_moves, memory, moves_db
                    )
                    phys_w = sum(
                        h.probability
                        * _physics_evidence_weight(
                            species_id,
                            h,
                            memory,
                            status=status,
                            item=it_id,
                            ability=known_ability,
                            use_defensive_evidence=config.use_defensive_damage_evidence,
                        )
                        for h in initial_spreads
                    )
                    post_items[it_id] = float(cnt) * neg_w * phys_w
                it_sum = sum(post_items.values())
                item_probs = (
                    {k: v / it_sum for k, v in post_items.items()}
                    if it_sum > 0.0
                    else _frequency_probabilities(prior_entry, "items", known=known_item)
                )
            else:
                item_probs = _frequency_probabilities(prior_entry, "items", known=known_item)
        else:
            reweighted_spreads = _reweight(
                species_id,
                initial_spreads,
                memory,
                status=status,
                item=known_item,
                ability=known_ability,
                use_defensive_evidence=config.use_defensive_damage_evidence,
            )
            top_spreads = sorted(reweighted_spreads, key=lambda h: -h.probability)[:MAX_SPREAD_HYPOTHESES]
            hypotheses = tuple(
                _normalize_hypotheses([(h.sp, h.nature, h.probability) for h in top_spreads])
            )
            item_probs = _frequency_probabilities(prior_entry, "items", known=known_item)
        beliefs.append(
            PokemonBelief(
                species_id=species_id,
                hypotheses=hypotheses,
                set_hypotheses=set_hyps,
                move_probabilities=move_probabilities,
                item_probabilities=item_probs,
                ability_probabilities=_frequency_probabilities(
                    prior_entry, "abilities", known=known_ability
                ),
                revealed_moves=tuple(sorted(revealed_moves))[:4],
                known_item=known_item,
                known_ability=known_ability,
                appeared=pokemon is not None,
                active=species_id in active_species,
                hp_fraction=float(
                    getattr(pokemon, "current_hp_fraction", 1.0) if pokemon is not None else 1.0
                ),
                fainted=bool(getattr(pokemon, "fainted", False)) if pokemon is not None else False,
            )
        )
    return beliefs
