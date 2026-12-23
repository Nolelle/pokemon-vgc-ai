"""Build a mechanics-exact Showdown branch root from one live public observation.

Public battles do not expose the server's private ``Battle`` object.  This module starts
a fresh local Showdown battle from our known team and a fog-safe opponent hypothesis,
then patches every currently observable mechanics field before any branch is evaluated.
Unknown opponent Stat Points, nature, unrevealed bring choices, or rejected-sheet sets
remain explicit estimates; they are information uncertainty, not hand-written battle
rules.  All transitions after the patch are executed by Showdown itself.
"""

from __future__ import annotations

import itertools
from collections.abc import Callable, Sequence
from dataclasses import dataclass

from poke_env.teambuilder.teambuilder import Teambuilder

from vgc import plan_value, speed_payoff
from vgc.battle_memory import BattleMemory
from vgc.damage import to_id
from vgc.data import load_items, load_learnsets, load_moves, load_species
from vgc.mechanics_state import _mega_forme_id, snapshot_battle
from vgc.models import PolicyConfig
from vgc.opponent_belief import build_opponent_beliefs
from vgc.rl.env import DEFAULT_SHOWDOWN_REPO, DirectBattle, SimWorker
from vgc.rl.exact_search import combine_belief_rankings
from vgc.rl.hidden_state import HiddenStateHypothesis, enumerate_hidden_state_hypotheses
from vgc.sets import (
    set_priors_for,
    usage_spreads_for,
    normalize_item,
    opponent_move_ids,
    opponent_spread_hypotheses,
    opponent_state,
)
from vgc.stats import STAT_IDS


def _base_species_id(species_id: str) -> str:
    data = load_species().get(species_id) or {}
    return to_id(data.get("baseSpecies")) or species_id


def _set_species_id(mon, base_id: str) -> str:
    """The species a mirror set must be BUILT as: the foe's real forme, not its base species.

    `_base_species_id` collapses every forme (Persian-Alola -> Persian, Gourgeist-Small ->
    Gourgeist, Rotom-Wash -> Rotom, Indeedee-F -> Indeedee), which is right for keying the
    belief tables but wrong for the Showdown set itself: the forme decides types, base
    stats, abilities and the learnset. Battle-only formes and Megas (Aegislash-Blade,
    Mimikyu-Busted, Charizard-Mega-Y, ...) are set up as their base: the team is built in
    base form and the public patch applies the battle forme afterwards.
    """

    forme_id = to_id(getattr(mon, "species", None))
    data = load_species().get(forme_id)
    if not data or data.get("isMega") or data.get("battleOnly"):
        # The forme it changes FROM (Floette-Mega <- Floette-Eternal), else the base species.
        parent = to_id(data.get("changesFrom")) if data else ""
        return parent if parent in load_species() else base_id
    return forme_id


def _learnset(forme_id: str, base_id: str) -> dict:
    learnsets = load_learnsets()
    return {**(learnsets.get(base_id) or {}), **(learnsets.get(forme_id) or {})}


def _ordered_unique(values):
    return list(dict.fromkeys(value for value in values if value))


def mirror_side(battle) -> str:
    """The seat our side holds in the mirror: the same one it holds in ``battle``.

    The observation's parser state (and its p1:/p2: wire idents) belongs to the seat
    it was observed from, and `DirectBattle.patch_public_state` can only reuse it as
    the decision view when the mirror seats us identically. Seating a p2 observation
    as mirror p1 left the search reading a template parser that the patch never
    updated: on 2026-10-05, 30% of p2 decisions searched the wrong active Pokemon
    and 24% the wrong weather, and exact-vs-exact A/A games went 63/37 to p1.
    Search the returned root from this side.
    """

    role = getattr(battle, "player_role", None)
    return role if role in ("p1", "p2") else "p1"


def _request_bring(battle) -> list[str]:
    """Base species ids of the four Pokemon our real request lists, in its order."""

    request = getattr(battle, "last_request", None)
    team = ((request or {}).get("side") or {}).get("pokemon") if isinstance(request, dict) else None
    return [
        _base_species_id(to_id(str(entry.get("details", "")).split(",")[0]))
        for entry in (team or [])
        if isinstance(entry, dict) and entry.get("details")
    ]


def _team_preview_order(packed_team: str, battle, config=None) -> str:
    entries = Teambuilder.parse_packed_team(packed_team)
    species = [to_id(entry.species or entry.nickname) for entry in entries]
    if config is not None and config.exact_mirror_own_order:
        # The real request IS the brought four (a trapped active leaves `available_switches`
        # empty, so the rebuilt bring picked arbitrary teammates and the bench was wrong).
        indices: list[int] = []
        for wanted_id in _request_bring(battle):
            match = next(
                (
                    index
                    for index, species_id in enumerate(species)
                    if index not in indices and _base_species_id(species_id) == wanted_id
                ),
                None,
            )
            if match is not None:
                indices.append(match)
        if len(indices) >= 4:
            return "team " + "".join(str(index + 1) for index in indices[:4])
    active = [
        _base_species_id(to_id(getattr(mon, "species", None)))
        for mon in (getattr(battle, "active_pokemon", None) or ())
        if mon is not None
    ]
    switches = [
        _base_species_id(to_id(getattr(mon, "species", None)))
        for slot in (getattr(battle, "available_switches", None) or ())
        for mon in slot
    ]
    fainted = [
        _base_species_id(to_id(getattr(mon, "species", None)))
        for mon in (getattr(battle, "team", None) or {}).values()
        if getattr(mon, "fainted", False)
    ]
    wanted = _ordered_unique([*active, *switches, *fainted])
    ordered_indices: list[int] = []
    for wanted_id in wanted:
        match = next(
            (
                index
                for index, species_id in enumerate(species)
                if index not in ordered_indices and _base_species_id(species_id) == wanted_id
            ),
            None,
        )
        if match is not None:
            ordered_indices.append(match)
    ordered_indices.extend(index for index in range(len(entries)) if index not in ordered_indices)
    # Champions VGC is bring-four. The first two digits become the current template
    # leads and the next two are a concrete bench hypothesis.
    return "team " + "".join(str(index + 1) for index in ordered_indices[:4])


def _known_opponent_by_species(battle) -> dict[str, object]:
    known: dict[str, object] = {}
    for mon in (getattr(battle, "opponent_team", None) or {}).values():
        species_id = _base_species_id(to_id(getattr(mon, "species", None)))
        known[species_id] = mon
    return known


def _revealed_nickname(mon) -> str | None:
    """The in-battle name of a revealed opponent Pokemon, if it is a usable set name."""

    try:
        name = str(getattr(mon, "name", "") or "").strip()
    except Exception:  # noqa: BLE001 - poke-env derives a default name from the dex
        return None
    if not name or "|" in name or "," in name or "]" in name or len(name) > 18:
        return None
    return name


def _evolved_mega_stone(mon) -> str | None:
    """The stone a revealed foe's CURRENT Mega forme requires, or None if not Mega-evolved.

    poke-env keeps the base species name through a Mega and never stores the stone (the
    `-mega` line's item is dropped), so a prior item guess could hand a Charizard that
    already became Mega-Y the X stone. The forme is the public fact; the stone follows
    from it (`requiredItem` in the exported species data).
    """

    forme_id = _mega_forme_id(
        to_id(getattr(mon, "species", None)),
        to_id(getattr(mon, "forme_change_ability", None)) or None,
    )
    if not forme_id:
        return None
    return to_id((load_species().get(forme_id) or {}).get("requiredItem")) or None


def _disabled_move_payload(battle) -> dict[str, dict[str, dict[str, str]]]:
    """``{our|opponent: {species_id: {disabledMove}}}`` for every Pokemon under Disable.

    poke-env keeps the Disable effect but not the move it shut off; the protocol memory
    recorded it from the ``-start`` line. A Pokemon whose Disable has since ended or been
    cleared by a switch has no Disable effect in the snapshot, so a stale record is never
    used.
    """

    memory = getattr(battle, "_vgc_battle_memory", None)
    disabled = getattr(memory, "disabled_moves", None)
    if not disabled:
        return {}
    state = snapshot_battle(battle)
    roles = {
        "our": getattr(memory, "our_role", None) or getattr(battle, "player_role", None),
        "opponent": getattr(memory, "opponent_role", None),
    }
    result: dict[str, dict[str, dict[str, str]]] = {}
    for key, side in (("our", state.our_side), ("opponent", state.opponent_side)):
        for mon in side.pokemon:
            if not any(effect.id == "disable" for effect in mon.effects):
                continue
            names = [
                to_id(mon.name), mon.base_species_id, mon.species_id,
            ]
            move = next(
                (
                    disabled[(roles[key], name)]
                    for name in names
                    if name and (roles[key], name) in disabled
                ),
                None,
            )
            if move is None:
                # The record keeps the forme it switched in as (Floette-Eternal); it may have
                # Mega Evolved since (Floette-Mega). Match by base species.
                species_db = load_species()

                def base(species_id: str) -> str:
                    entry = species_db.get(species_id) or {}
                    return to_id(entry.get("baseSpecies")) or species_id

                move = next(
                    (
                        recorded
                        for (role, sp), recorded in disabled.items()
                        if role == roles[key] and sp and base(sp) == base(mon.species_id)
                    ),
                    None,
                )
            if move:
                result.setdefault(key, {})[mon.species_id] = {"disabledMove": move}
    return result


def _own_request_order(battle) -> list[str]:
    """Our team's names in Showdown's own side order, from the real request.

    ``side.pokemon`` in the request IS the simulator's order (actives first, then the bench).
    The exact search resolves ``switch <name>`` to a 1-based position against THIS request, so
    the mirror has to hold the same order or a position means a different Pokemon there; a
    random drag (Dragon Tail, Red Card) also samples from this order.
    """

    request = getattr(battle, "last_request", None)
    if not isinstance(request, dict):
        return []
    team = (request.get("side") or {}).get("pokemon") or []
    return [
        str(entry.get("ident", "")).split(": ", 1)[-1]
        for entry in team
        if isinstance(entry, dict) and entry.get("ident")
    ]


def _fallback_moves(species_id: str, base_id: str | None = None) -> list[str]:
    learnset = list(_learnset(species_id, base_id or species_id).keys())
    moves = load_moves()
    ranked = sorted(
        learnset,
        key=lambda move_id: (
            move_id != "protect",
            -int((moves.get(move_id) or {}).get("basePower") or 0),
            move_id,
        ),
    )
    return ranked[:4]


def _usual_ability(set_species: str, species_id: str, priors: dict) -> str:
    """The legal ability seen most in public games, or the first listed if none was seen.

    The species' listing order says nothing about use: Incineroar lists Blaze first.
    """

    listed = (load_species().get(set_species) or {}).get("abilities") or {}
    legal = [to_id(name) for name in listed.values()]
    by_species = priors.get("species") or {}
    for key in (set_species, species_id):
        seen = (by_species.get(key) or {}).get("abilities") or {}
        counts = [int(seen.get(ability, 0)) for ability in legal]
        if any(counts):
            return legal[counts.index(max(counts))]
    return next(iter(legal), "")


def _opponent_sets(
    battle,
    config: PolicyConfig,
    spreads: dict[str, tuple[dict[str, int], str]] | None = None,
    set_assignments: dict[str, dict[str, object]] | None = None,
    brought: tuple[str, ...] | None = None,
) -> list[dict[str, object]]:
    """Six opponent sets rebuilt from public information only.

    ``spreads`` overrides the hidden Stat Points/nature for the species it names, so a
    caller can build one root per belief in the distribution instead of hardening
    `opponent_state`'s single most-popular guess into a fact. Species it omits keep
    that point estimate.
    """

    preview = list(getattr(battle, "teampreview_opponent_team", None) or ())
    known = _known_opponent_by_species(battle)
    active_ids = [
        _base_species_id(to_id(getattr(mon, "species", None)))
        for mon in (getattr(battle, "opponent_active_pokemon", None) or ())
        if mon is not None
    ]
    preview_by_id = {
        _base_species_id(to_id(getattr(mon, "species", None))): mon for mon in preview
    }
    # Once a Pokemon has appeared, it is publicly known to be one of the brought four.
    # Keep all such species ahead of preview-only possibilities so a later-turn mirror
    # cannot accidentally leave a fainted former active outside its concrete bring.
    ordered_ids = _ordered_unique([*active_ids, *known, *(brought or ()), *preview_by_id])
    priors = set_priors_for(config)
    legal_items = load_items()
    used_items: set[str] = set()
    evolved_stones: dict[str, str] = {}
    if config.exact_mirror_opponent_mega:
        for species_id in ordered_ids:
            stone = _evolved_mega_stone(known.get(species_id))
            if stone:
                evolved_stones[species_id] = stone
        # Reserved up front so another foe's prior guess cannot take an evolved foe's stone.
        used_items.update(evolved_stones.values())
    result: list[dict[str, object]] = []
    for species_id in ordered_ids:
        mon = known.get(species_id) or preview_by_id[species_id]
        set_species = (
            _set_species_id(mon, species_id) if config.exact_mirror_foe_forme else species_id
        )
        state = opponent_state(mon, usage=usage_spreads_for(config))
        set_assignment = (set_assignments or {}).get(species_id) or {}
        assigned_moves = [to_id(move) for move in set_assignment.get("moves", [])]
        moves = [
            move_id
            for move_id in (
                assigned_moves
                or opponent_move_ids(mon, priors=priors, config=config)
            )
            if move_id in _learnset(set_species, species_id)
        ][:4]
        if config.exact_mirror_keep_revealed_moves:
            # Every move the foe has shown must exist in its mirror set, whatever a belief
            # or the learnset filter says: Showdown's request offers it (a locked Solar Beam)
            # and the parser rejects a request for a move the Pokemon does not know.
            revealed = [
                move_id
                for move_id in (to_id(raw) for raw in (getattr(mon, "moves", None) or {}))
                if move_id
            ]
            for move_id in revealed:
                if move_id in moves:
                    continue
                if len(moves) < 4:
                    moves.append(move_id)
                else:
                    spare = [i for i, m in enumerate(moves) if m not in revealed]
                    if spare:
                        moves[spare[-1]] = move_id
        if not moves:
            moves = _fallback_moves(set_species, species_id)
        item = normalize_item(getattr(mon, "item", None)) or normalize_item(
            set_assignment.get("item")
        )
        prior = ((priors.get("species") or {}).get(species_id) or {})
        if not item:
            ranked_items = sorted(
                (prior.get("items") or {}).items(), key=lambda row: (-row[1], row[0])
            )
            item = next(
                (
                    item_id
                    for item_id, _count in ranked_items
                    if item_id in legal_items and item_id not in used_items
                ),
                None,
            )
        if species_id in evolved_stones:
            item = evolved_stones[species_id]
        elif item in used_items:
            ranked_items = sorted(
                (prior.get("items") or {}).items(), key=lambda row: (-row[1], row[0])
            )
            item = next(
                (
                    item_id
                    for item_id, _count in ranked_items
                    if item_id in legal_items and item_id not in used_items
                ),
                None,
            )
        if item:
            used_items.add(item)
        ability = to_id(getattr(mon, "ability", None)) or to_id(
            set_assignment.get("ability")
        )
        if not ability:
            ability = _usual_ability(set_species, species_id, priors)
        believed = (spreads or {}).get(species_id)
        spread = (believed[0] if believed else state.sp_spread) or dict.fromkeys(STAT_IDS, 0)
        nature = (believed[1] if believed else state.nature) or "serious"
        # A revealed Pokemon keeps the opponent's nickname: branch parsers start from the
        # observation, whose team is keyed by it ("p1: Vinny"), so a species-named mirror
        # mon read as a fifth Pokemon and crashed the judge for the whole game.
        nickname = _revealed_nickname(mon) if species_id in known else None
        extra = {"gender": set_assignment["gender"]} if set_assignment.get("gender") else {}
        result.append(
            {
                **extra,  # offline oracle audit only; real beliefs never carry a gender
                "name": nickname or species_id,
                "species": set_species,
                "item": item or "",
                "ability": ability,
                "moves": moves,
                "nature": nature,
                "evs": {stat: int(spread.get(stat, 0) or 0) for stat in STAT_IDS},
                "ivs": dict.fromkeys(STAT_IDS, 31),
                "level": 50,
            }
        )
    if len(result) != 6:
        raise ValueError(
            "an exact live mirror needs all six opponent preview species; "
            f"the public observation currently has {len(result)}"
        )
    return result


def _active_opponent_species(battle) -> list[str]:
    return _ordered_unique(
        _base_species_id(to_id(getattr(mon, "species", None)))
        for mon in (getattr(battle, "opponent_active_pokemon", None) or ())
        if mon is not None
    )


def _species_spread_beliefs(
    battle, config: PolicyConfig, memory, limit: int
) -> dict[str, list[tuple[dict, str, float]]]:
    """Per-species spread beliefs, POSTERIOR where the battle has told us something.

    `vgc.opponent_belief.build_opponent_beliefs` starts from the same corpus weights that
    `vgc.sets.opponent_spread_hypotheses` returns, then reweights them by what this battle
    has actually shown -- who moved first at what speed, and how hard a move hit. Using
    the static prior when that evidence exists would throw away the only opponent
    information a real game ever hands us.

    Falls back to the flat corpus prior when no memory is available (offline callers and
    unit tests), which is the same distribution before any evidence arrives.
    """

    species_ids = _active_opponent_species(battle)
    if memory is None:
        return {
            species_id: opponent_spread_hypotheses(species_id, usage_spreads_for(config), limit=limit)
            for species_id in species_ids
        }
    posterior = {
        belief.species_id: belief
        for belief in build_opponent_beliefs(battle, memory, config)
    }
    result: dict[str, list[tuple[dict, str, float]]] = {}
    for species_id in species_ids:
        belief = posterior.get(species_id)
        if belief is None or not belief.hypotheses:
            result[species_id] = opponent_spread_hypotheses(species_id, usage_spreads_for(config), limit=limit)
            continue
        kept = sorted(
            belief.hypotheses, key=lambda entry: -entry.probability
        )[:limit]
        total = sum(entry.probability for entry in kept)
        if total <= 0.0:
            result[species_id] = opponent_spread_hypotheses(species_id, usage_spreads_for(config), limit=limit)
            continue
        result[species_id] = [
            (entry.sp, entry.nature, entry.probability / total) for entry in kept
        ]
    return result


def _spread_beliefs(battle, config: PolicyConfig, memory=None) -> list[tuple[float, dict]]:
    """Weighted Stat Point/nature beliefs for the opponent's ACTIVE Pokemon.

    Only the active pair varies. Their spreads decide this turn's damage, speed order,
    and survival, which is what the search is actually asking about; branching the bench
    too would multiply Showdown roots for hypotheses that cannot change the current
    ranking. Benched species keep `opponent_state`'s point estimate.

    Returns ``(probability, {species_id: (spread, nature)})`` pairs, most likely first
    and renormalized after the cap. A cap of 1 returns exactly one belief holding
    each species' most likely spread; the shipped default keeps multiple.
    """

    limit = config.exact_search_spread_hypotheses
    if limit < 1:
        raise ValueError(
            f"exact_search_spread_hypotheses must be at least 1, got {limit!r}"
        )
    by_species = _species_spread_beliefs(battle, config, memory, limit)
    per_species = [
        (species_id, by_species[species_id])
        for species_id in _active_opponent_species(battle)
    ]
    if not per_species:
        return [(1.0, {})]
    combined: list[tuple[float, dict]] = []
    for choice in itertools.product(*(hypotheses for _species, hypotheses in per_species)):
        weight = 1.0
        assignment: dict[str, tuple[dict[str, int], str]] = {}
        for (species_id, _hypotheses), (spread, nature, probability) in zip(
            per_species, choice, strict=True
        ):
            weight *= probability
            assignment[species_id] = (spread, nature)
        combined.append((weight, assignment))
    combined.sort(key=lambda row: row[0], reverse=True)
    combined = combined[:limit]
    total = sum(weight for weight, _assignment in combined)
    return [(weight / total, assignment) for weight, assignment in combined]


def _is_mega_stone(item_id: str | None) -> bool:
    if not item_id:
        return False
    entry = load_items().get(to_id(item_id))
    return bool(entry and entry.get("megaStone"))


def _set_beliefs(battle, config: PolicyConfig, memory=None) -> list[tuple[float, dict]]:
    """Joint move/item/ability possibilities for the active opponent Pokemon."""

    limit = int(config.exact_search_set_hypotheses)
    if limit < 1:
        raise ValueError("exact_search_set_hypotheses must be at least 1")
    mem = (
        memory
        or getattr(battle, "_vgc_battle_memory", None)
        or BattleMemory("live-mirror")
    )
    beliefs = {
        belief.species_id: belief
        for belief in build_opponent_beliefs(battle, mem, config)
    }
    axes: list[tuple[str, list]] = []
    for species_id in _active_opponent_species(battle):
        belief = beliefs.get(species_id)
        entries = list(belief.set_hypotheses if belief is not None else ())
        if not entries:
            continue
        axes.append((species_id, entries[:limit]))
    if not axes:
        return [(1.0, {})]

    known = _known_opponent_by_species(battle)
    evolved_mega_species: set[str] = set()
    revealed_mega_species: set[str] = set()
    for species_id, mon in known.items():
        if _evolved_mega_stone(mon) or (
            mem.opponent_role and mem.mega_forme(mem.opponent_role, species_id)
        ):
            evolved_mega_species.add(species_id)
        elif _is_mega_stone(getattr(mon, "item", None)):
            revealed_mega_species.add(species_id)
    has_non_mega = {
        sp: any(not _is_mega_stone(entry.item) for entry in entries)
        for sp, entries in axes
    }

    raw_entries: list[tuple[tuple[int, ...], float, dict[str, dict[str, object]], list[str]]] = []
    for index_tuple in itertools.product(*(range(len(entries)) for _species, entries in axes)):
        weight = 1.0
        assignment: dict[str, dict[str, object]] = {}
        unrev_mega_holders: list[str] = []
        for (species_id, entries), entry_idx in zip(axes, index_tuple, strict=True):
            entry = entries[entry_idx]
            weight *= entry.probability
            if (
                _is_mega_stone(entry.item)
                and species_id not in evolved_mega_species
                and species_id not in revealed_mega_species
            ):
                unrev_mega_holders.append(species_id)
            assignment[species_id] = {
                "moves": entry.moves,
                "item": entry.item,
                "ability": entry.ability,
                "source": entry.source,
            }
        raw_entries.append((index_tuple, weight, assignment, unrev_mega_holders))

    has_single_mega_world = any(len(holders) <= 1 for _, _, _, holders in raw_entries)
    combined_entries: list[tuple[tuple[int, ...], float, dict[str, dict[str, object]]]] = []
    for index_tuple, weight, assignment, unrev_mega_holders in raw_entries:
        if evolved_mega_species:
            for sp in unrev_mega_holders:
                if has_non_mega.get(sp):
                    weight *= 0.05
        elif has_single_mega_world and len(unrev_mega_holders) >= 2:
            weight *= 0.05
        combined_entries.append((index_tuple, weight, assignment))

    by_idx = {idx_t: (weight, assignment) for idx_t, weight, assignment in combined_entries}
    base_idx = max(combined_entries, key=lambda row: (row[1], -sum(row[0])))[0]
    picked_indices: list[tuple[int, ...]] = [base_idx]
    seen_indices: set[tuple[int, ...]] = {base_idx}

    max_rank = max(len(entries) for _species, entries in axes)
    for rank in range(max_rank):
        for axis_k, (_species, entries) in enumerate(axes):
            if len(picked_indices) >= limit:
                break
            if rank < len(entries):
                cand_idx = tuple(
                    rank if j == axis_k else base_idx[j] for j in range(len(axes))
                )
                if cand_idx not in seen_indices and cand_idx in by_idx:
                    picked_indices.append(cand_idx)
                    seen_indices.add(cand_idx)
        if len(picked_indices) >= limit:
            break

    if len(picked_indices) < limit:
        for idx_t, _weight, _assignment in sorted(
            combined_entries, key=lambda row: (-row[1], str(row[2]))
        ):
            if len(picked_indices) >= limit:
                break
            if idx_t not in seen_indices:
                picked_indices.append(idx_t)
                seen_indices.add(idx_t)

    kept = [by_idx[idx_t] for idx_t in picked_indices[:limit]]
    kept.sort(key=lambda row: (-row[0], str(row[1])))
    total = sum(weight for weight, _assignment in kept)
    return [(weight / total, assignment) for weight, assignment in kept]


def _bring_beliefs(battle, config: PolicyConfig) -> list[tuple[float, tuple[str, ...]]]:
    """Plausible brought-four sets consistent with every public appearance."""

    limit = int(config.exact_search_bring_hypotheses)
    if limit < 1:
        raise ValueError("exact_search_bring_hypotheses must be at least 1")
    preview = _ordered_unique(
        _base_species_id(to_id(getattr(mon, "species", None)))
        for mon in (getattr(battle, "teampreview_opponent_team", None) or ())
    )
    appeared = set(_known_opponent_by_species(battle))
    if len(preview) < 4:
        return [(1.0, tuple(preview))]
    candidates: list[tuple[float, tuple[str, ...]]] = []
    try:
        from vgc.preview_predict import bring4_distribution, predict_preview_hybrid

        ours = [
            _base_species_id(to_id(getattr(mon, "species", None)))
            for mon in (getattr(battle, "teampreview_team", None) or ())
        ]
        predicted = bring4_distribution(predict_preview_hybrid(preview, ours, config))
        for indices, probability in predicted:
            brought = tuple(preview[index] for index in indices)
            if appeared.issubset(brought):
                candidates.append((probability, brought))
    except (AttributeError, IndexError, KeyError, TypeError, ValueError):
        candidates = []
    if not candidates:
        candidates = [
            (1.0, tuple(combo))
            for combo in itertools.combinations(preview, 4)
            if appeared.issubset(combo)
        ]
    candidates.sort(key=lambda row: (-row[0], row[1]))
    kept = candidates[:limit]
    total = sum(weight for weight, _brought in kept) or float(len(kept))
    return [(weight / total, brought) for weight, brought in kept]


@dataclass(frozen=True)
class MirrorHypothesis:
    """One complete belief about everything the opponent has not shown us.

    Two independent kinds of hidden information are combined here: Stat Points/nature,
    which are baked into the team a mirror root is STARTED from, and sleep/confusion
    timers, which are patched onto an existing root. `LiveExactMirror.rebase` relies on
    that split -- changing timers re-patches, changing spreads has to rebuild.
    """

    weight: float
    spreads: dict
    timers: HiddenStateHypothesis | None = None
    sets: dict | None = None
    brought: tuple[str, ...] = ()

    @property
    def spread_key(self) -> tuple:
        spread_key = tuple(
            (species_id, tuple(sorted(spread.items())), nature)
            for species_id, (spread, nature) in sorted(self.spreads.items())
        )
        set_key = tuple(
            (
                species_id,
                tuple(values.get("moves", ())),
                values.get("item"),
                values.get("ability"),
            )
            for species_id, values in sorted((self.sets or {}).items())
        )
        return spread_key, set_key, tuple(self.brought)

    @property
    def payload(self) -> dict:
        return self.timers.payload if self.timers is not None else {}


def _hypothesis_distance(left: MirrorHypothesis, right: MirrorHypothesis) -> int:
    """Count hidden-information families that differ between two legal roots."""

    left_spreads, left_sets, left_brought = left.spread_key
    right_spreads, right_sets, right_brought = right.spread_key
    return sum(
        (
            left_spreads != right_spreads,
            left_sets != right_sets,
            left_brought != right_brought,
            left.payload != right.payload,
        )
    )


def _compress_hypotheses(
    hypotheses: list[MirrorHypothesis], limit: int
) -> tuple[list[MirrorHypothesis], float, list[MirrorHypothesis]]:
    """Choose diverse legal representatives and assign all belief mass to them."""

    if len(hypotheses) <= limit:
        return hypotheses, sum(entry.weight for entry in hypotheses), []
    ranked = sorted(hypotheses, key=lambda entry: -entry.weight)
    selected = [ranked[0]]
    selected_ids = {id(ranked[0])}
    seen_set_keys = {ranked[0].spread_key[1]}
    unseen_set_keys: list[tuple] = []
    for entry in ranked[1:]:
        sk = entry.spread_key[1]
        if sk not in seen_set_keys and sk not in unseen_set_keys:
            unseen_set_keys.append(sk)
    # Ensure every distinct joint move/item/ability assignment gets a representative world
    # while maximizing spread/bring diversity, before filling remaining budget by distance.
    for sk in unseen_set_keys:
        if len(selected) >= limit:
            break
        candidates = [
            entry
            for entry in ranked
            if entry.spread_key[1] == sk and id(entry) not in selected_ids
        ]
        if not candidates:
            continue
        chosen = max(
            candidates,
            key=lambda entry: (
                min(_hypothesis_distance(entry, kept) for kept in selected),
                entry.weight,
            ),
        )
        selected.append(chosen)
        selected_ids.add(id(chosen))
        seen_set_keys.add(sk)
    while len(selected) < limit:
        remaining = [entry for entry in ranked if id(entry) not in selected_ids]
        chosen = max(
            remaining,
            key=lambda entry: (
                min(_hypothesis_distance(entry, kept) for kept in selected),
                entry.weight,
            ),
        )
        selected.append(chosen)
        selected_ids.add(id(chosen))
    excluded = [entry for entry in ranked if id(entry) not in selected_ids]
    direct_mass = sum(entry.weight for entry in selected)
    assigned = [0.0] * len(selected)
    for entry in ranked:
        best_index = min(
            range(len(selected)),
            key=lambda index: (
                _hypothesis_distance(entry, selected[index]),
                -selected[index].weight,
                index,
            ),
        )
        assigned[best_index] += entry.weight
    compressed = [
        MirrorHypothesis(
            weight=assigned[index],
            spreads=entry.spreads,
            timers=entry.timers,
            sets=entry.sets,
            brought=entry.brought,
        )
        for index, entry in enumerate(selected)
    ]
    return compressed, direct_mass, excluded


@dataclass(frozen=True)
class BranchSensitivity:
    """Whether excluded belief branches would have changed the searched top action."""

    excluded_branches_checked: int
    flipping_branches: int
    flipping_mass: float


def _top_order_message(ranking: Sequence) -> str | None:
    if not ranking:
        return None
    return ranking[0].order.message


def branch_sensitivity(
    rank_fn: Callable[[MirrorHypothesis], Sequence],
    representatives: Sequence[MirrorHypothesis],
    excluded: Sequence[MirrorHypothesis],
) -> BranchSensitivity:
    """Compare each excluded hypothesis's top action to the representatives' combined top.

    ``rank_fn`` maps one hypothesis to a ranked list of orders. Live play does not call
    this: searching the dropped branches is an audit cost, not a decision cost.
    """

    if not representatives:
        raise ValueError("branch sensitivity needs at least one representative")
    combined = combine_belief_rankings(
        [(entry.weight, list(rank_fn(entry))) for entry in representatives]
    )
    representative_top = _top_order_message(combined)
    flipping_branches = 0
    flipping_mass = 0.0
    for hypothesis in excluded:
        if _top_order_message(rank_fn(hypothesis)) != representative_top:
            flipping_branches += 1
            flipping_mass += hypothesis.weight
    return BranchSensitivity(
        excluded_branches_checked=len(excluded),
        flipping_branches=flipping_branches,
        flipping_mass=flipping_mass,
    )


def compute_mirror_hypotheses(
    battle,
    config: PolicyConfig,
    memory=None,
) -> tuple[list[MirrorHypothesis], dict[str, object], list[MirrorHypothesis]]:
    """Pure-Python fog-safe hidden-information beliefs (zero Node.js worker required).

    Returns ``(combined_hypotheses, audit_dict, excluded_hypotheses)``.
    """
    snap = snapshot_battle(
        battle,
        opponent_mega_unknown=config.exact_mirror_opponent_mega,
        champions_pp=config.exact_mirror_champions_pp,
    )
    timers = enumerate_hidden_state_hypotheses(snap, config)
    spreads = _spread_beliefs(battle, config, memory)
    sets = _set_beliefs(battle, config, memory)
    brought = _bring_beliefs(battle, config)
    combined = [
        MirrorHypothesis(
            weight=spread_weight * set_weight * bring_weight * timer.weight,
            spreads=spread_assignment,
            timers=timer,
            sets=set_assignment,
            brought=bring_assignment,
        )
        for spread_weight, spread_assignment in spreads
        for set_weight, set_assignment in sets
        for bring_weight, bring_assignment in brought
        for timer in timers
    ]
    combined.sort(key=lambda entry: -entry.weight)
    total_count = len(combined)
    limit = int(config.exact_search_total_hypotheses)
    if limit < 1:
        raise ValueError("exact_search_total_hypotheses must be at least 1")
    kept, direct_mass, excluded = _compress_hypotheses(combined, limit)
    retained_mass = sum(entry.weight for entry in kept)
    combined = [
        MirrorHypothesis(
            weight=entry.weight / retained_mass,
            spreads=entry.spreads,
            timers=entry.timers,
            sets=entry.sets,
            brought=entry.brought,
        )
        for entry in kept
    ]
    audit: dict[str, object] = {
        "total_before_cap": total_count,
        "searched": len(combined),
        "retained_probability_mass": retained_mass,
        "direct_representative_mass": direct_mass,
        "compressed": total_count > len(combined),
        "spread_branches": len(spreads),
        "set_branches": len(sets),
        "bring_branches": len(brought),
        "timer_branches": len(timers),
    }
    combined.sort(key=lambda entry: (entry.spread_key, -entry.weight))
    return combined, audit, list(excluded)


@dataclass
class LiveExactMirror:
    """Own one local Showdown worker and rebuild a current-state root per decision."""

    own_packed_team: str
    config: PolicyConfig
    showdown_repo: object = DEFAULT_SHOWDOWN_REPO

    def __post_init__(self) -> None:
        if self.config.exact_search_field_measured_plan:
            plan_value.register_own_team(self.own_packed_team)
        if self.config.exact_search_field_measured_speed:
            speed_payoff.register_own_team(self.own_packed_team)
        self.worker = SimWorker(self.showdown_repo)
        self._counter = itertools.count()
        self._root_spread_key: tuple | None = None
        self.last_hypothesis_audit: dict[str, object] = {}
        self.last_excluded_hypotheses: list[MirrorHypothesis] = []
        self._last_representatives: list[MirrorHypothesis] = []

    def patch_options(self) -> dict[str, bool]:
        """Which reconstruction fixes the public patch applies (see the PolicyConfig knobs)."""

        config = self.config
        return {
            "hpScale": config.exact_mirror_hp_scale,
            "keepHiddenItems": config.exact_mirror_keep_hidden_items,
            "megaStats": config.exact_mirror_mega_stats,
            "restoreState": config.exact_mirror_restore_state,
            "gender": config.exact_mirror_gender,
            "stallDuration": config.exact_mirror_stall_duration,
            "faintedState": config.exact_mirror_fainted_state,
            "volatileTimers": config.exact_mirror_volatile_timers,
            "bookkeeping": config.exact_mirror_public_bookkeeping,
        }

    def _hidden_payload(self, battle, hypothesis) -> dict | None:
        """The hypothesis's hidden timers plus public history the snapshot cannot carry."""

        payload = hypothesis.payload if hypothesis is not None else None
        merged = {
            side: {species_id: dict(facts) for species_id, facts in species.items()}
            for side, species in (payload or {}).items()
        }
        if self.config.exact_mirror_restore_state:
            for side, by_species in _disabled_move_payload(battle).items():
                for species_id, facts in by_species.items():
                    merged.setdefault(side, {}).setdefault(species_id, {}).update(facts)
        if self.config.exact_mirror_public_bookkeeping:
            history = self._public_history(battle)
            if history:
                merged["history"] = history  # type: ignore[assignment]
        if self.config.exact_mirror_own_order:
            order = _own_request_order(battle)
            if order:
                merged["ownOrder"] = order  # type: ignore[assignment]
        return merged or None

    def _public_history(self, battle) -> dict | None:
        """Protocol-derived facts Showdown reads that the snapshot does not carry."""

        memory = getattr(battle, "_vgc_battle_memory", None)
        if memory is None:
            return None
        state = self._snapshot(battle)
        turn = int(state.turn or 0)
        our_role = getattr(memory, "our_role", None) or getattr(battle, "player_role", None)
        roles = {"our": our_role, "opponent": getattr(memory, "opponent_role", None)}
        history: dict = {"lastMove": memory.last_move_used}
        for key, side in (("our", state.our_side), ("opponent", state.opponent_side)):
            role = roles[key]
            if role is None:
                continue
            locked = {}
            for mon in side.pokemon:
                move = memory.locked_move(role, mon.name, turn)
                if move and not mon.fainted and not any(e.id == "confusion" for e in mon.effects):
                    locked[mon.name] = move
            history[key] = {
                "locked": locked,
                "acted": [
                    mon.name for mon in side.pokemon if mon.name and memory.has_acted(role, mon.name)
                ],
                "lostLastTurn": memory.lost_pokemon_last_turn(role, turn),
                "faintCount": memory.faint_count(role),
            }
        # Our own request is authoritative: a hard-locked slot lists a single move, no target.
        from vgc.actions import locked_move_ids

        for slot, move_id in locked_move_ids(battle).items():
            actives = list(getattr(battle, "active_pokemon", None) or ())
            if slot < len(actives) and actives[slot] is not None and move_id != "struggle":
                history.setdefault("our", {}).setdefault("locked", {})[actives[slot].name] = move_id
        return history

    def _snapshot(self, battle):
        return snapshot_battle(
            battle,
            opponent_mega_unknown=self.config.exact_mirror_opponent_mega,
            champions_pp=self.config.exact_mirror_champions_pp,
        )

    def hypotheses(self, battle, memory=None) -> list[MirrorHypothesis]:
        """Every hidden-information belief for this observation, most likely first.

        The cross product of the opponent's possible Stat Point spreads
        (`exact_search_spread_hypotheses`) and their possible sleep/confusion timers
        (`exact_search_state_hypotheses`). At the shipped defaults this is exactly the
        timer branches, carrying the single most likely spread -- unchanged behavior.

        Passing ``memory`` (a `vgc.battle_memory.BattleMemory`) uses the POSTERIOR spread
        distribution -- the corpus prior reweighted by the speed and damage this battle
        has actually shown -- instead of the flat prior. Omitting it is the pre-battle
        distribution, which is all an offline caller with no history has.

        Ordered spread-major, most likely first within each spread, so :meth:`rebase`
        pays one team-preview start per spread rather than one per branch.
        """

        combined, audit, excluded = compute_mirror_hypotheses(battle, self.config, memory=memory)
        self.last_excluded_hypotheses = excluded
        self.last_hypothesis_audit = audit
        self._last_representatives = list(combined)
        return combined

    def record_branch_sensitivity(
        self,
        rank_fn: Callable[[MirrorHypothesis], Sequence],
        representatives: Sequence[MirrorHypothesis] | None = None,
    ) -> BranchSensitivity:
        """Audit excluded branches against searched representatives. Not used in live play."""

        kept = list(self._last_representatives if representatives is None else representatives)
        result = branch_sensitivity(rank_fn, kept, self.last_excluded_hypotheses)
        self.last_hypothesis_audit = {
            **self.last_hypothesis_audit,
            "excluded_branches_checked": result.excluded_branches_checked,
            "flipping_branches": result.flipping_branches,
            "flipping_mass": result.flipping_mass,
        }
        return result

    def build(
        self, battle, hypothesis: MirrorHypothesis | HiddenStateHypothesis | None = None
    ) -> DirectBattle:
        """Rebuild the current public state under one belief about hidden information.

        Omitting ``hypothesis`` leaves the worker on its own conservative default. Use
        :meth:`hypotheses` and pass each belief in turn when the caller wants the hidden
        spreads and privately rolled durations averaged rather than assumed.
        """

        battle_id = f"live-mirror-{next(self._counter)}"
        spreads = getattr(hypothesis, "spreads", None)
        self._root_spread_key = getattr(hypothesis, "spread_key", None)
        opponent_sets = _opponent_sets(
            battle,
            self.config,
            spreads,
            getattr(hypothesis, "sets", None),
            getattr(hypothesis, "brought", None),
        )
        side = self.side_for(battle)
        other = "p2" if side == "p1" else "p1"
        teams = {side: self.own_packed_team, other: opponent_sets}
        # Branch parsers start from a copy of the observation, which keeps the real
        # account names; Showdown's `|win|` line names the simulator's players. They must
        # agree, or a winning branch reads as a loss (-10,000) on any named account.
        usernames = {
            side: getattr(battle, "player_username", None) or side,
            other: getattr(battle, "opponent_username", None) or other,
        }
        if usernames[side] == usernames[other]:
            usernames = {"p1": "p1", "p2": "p2"}
        root = DirectBattle.start(
            self.worker,
            battle_id,
            teams["p1"],
            teams["p2"],
            seed=[1, 2, 3, 4],
            usernames=usernames,
        )
        try:
            root.step(
                {
                    side: _team_preview_order(self.own_packed_team, battle, self.config),
                    # Opponent sets were ordered with the current active pair first.
                    other: "team 1234",
                }
            )
            root.patch_public_state(
                self._snapshot(battle),
                perspective=side,
                observation_battle=battle,
                hidden_hypothesis=self._hidden_payload(battle, hypothesis),
                opponent_mega=self.config.exact_mirror_opponent_mega,
                options=self.patch_options(),
            )
            return root
        except Exception:
            root.close()
            raise

    def rebase(
        self,
        root: DirectBattle,
        battle,
        hypothesis: MirrorHypothesis | HiddenStateHypothesis,
    ) -> DirectBattle:
        """Move an existing mirror root onto a different belief.

        ``patchPublic`` rewrites the whole battle from the supplied snapshot, so one
        Showdown battle can serve every hidden-TIMER branch instead of paying a fresh
        team-preview start per hypothesis. A different hidden SPREAD cannot be patched
        the same way -- Stat Points are baked into the team the battle started from -- so
        that case closes this root and starts a new one.
        """

        wanted = getattr(hypothesis, "spread_key", None)
        if wanted != self._root_spread_key:
            root.close()
            return self.build(battle, hypothesis)
        root.patch_public_state(
            self._snapshot(battle),
            perspective=self.side_for(battle),
            observation_battle=battle,
            hidden_hypothesis=self._hidden_payload(battle, hypothesis),
            opponent_mega=self.config.exact_mirror_opponent_mega,
            options=self.patch_options(),
        )
        return root

    @staticmethod
    def side_for(battle) -> str:
        """See `mirror_side`."""

        return mirror_side(battle)

    def close(self) -> None:
        self.worker.close()
