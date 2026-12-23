"""Persistent, per-battle strategic memory.

The evaluator's normal ``_Context`` is intentionally a snapshot of one turn.  This
module supplies the missing longitudinal layer: what the preview plan was, how that
plan changed as Pokemon fainted, what the opponent has actually shown, and which lines
we chose on earlier turns.  It stores facts and summaries only; strategic weights stay
in :class:`vgc.models.PolicyConfig` and position scoring stays in ``vgc.search``.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field, replace
from functools import lru_cache
from typing import Any, Iterable

from vgc.clock import cancelled
from vgc.damage import _SPREAD_TARGETS, to_id
from vgc.data import load_moves, load_species


@dataclass(frozen=True)
class SpeedObservation:
    """A fog-safe relative Speed fact inferred from one same-priority move pair."""

    opponent_species: str
    threshold: float
    relation: str  # "at_least" or "at_most" effective Speed
    weather: str | None = None
    tailwind: bool = False
    trick_room: bool = False
    status: str | None = None
    item: str | None = None
    ability: str | None = None
    opponent_forme: str | None = None


@dataclass(frozen=True)
class DefensiveDamageObservation:
    """Damage WE dealt to an opponent: narrows that opponent's defensive spread."""

    opponent_species: str
    move_id: str
    attacker_state: Any
    damage_fraction: float
    weather: str | None = None
    terrain: str | None = None
    screens: frozenset[str] = frozenset()
    item: str | None = None
    ability: str | None = None
    num_targets: int = 1
    crit: bool = False
    boosts: dict[str, int] = field(default_factory=dict)
    status: str | None = None
    hp_fraction_before: float = 1.0
    opponent_forme: str | None = None
    at_least: bool = False  # see `_damage_was_cut_short`


@dataclass(frozen=True)
class DamageObservation:
    """Direct move damage that can narrow an opponent's possible stat spread."""

    opponent_species: str
    move_id: str
    target_species: str
    damage_fraction: float
    target_state: Any
    weather: str | None = None
    terrain: str | None = None
    screens: frozenset[str] = frozenset()
    item: str | None = None
    ability: str | None = None
    num_targets: int = 1
    crit: bool = False
    opponent_forme: str | None = None
    at_least: bool = False  # see `_damage_was_cut_short`


# Moves that lock their user in for 2-3 turns (`lockedmove`), then confuse it.
LOCKING_MOVES = frozenset({"outrage", "thrash", "petaldance", "ragingfury"})


def _side(token: object) -> str | None:
    text = str(token or "")
    return text[:2] if len(text) >= 2 and text[0] == "p" and text[1].isdigit() else None


def _display_name(token: object) -> str:
    text = str(token or "")
    return text.split(":", 1)[-1].strip()


_PRIORITY_STATUS_ABILITIES = frozenset({"prankster", "myceliummight"})


@lru_cache(maxsize=1)
def _species_ability_sets() -> dict[str, frozenset[str]]:
    out: dict[str, frozenset[str]] = {}
    for sid, entry in load_species().items():
        if not isinstance(entry, dict):
            continue
        abs_set = frozenset(
            ab for raw in (entry.get("abilities") or {}).values() if (ab := to_id(raw))
        )
        out[sid] = abs_set
    return out


def _can_have_dynamic_priority(
    species_id: str, forme_id: str | None, move_id: str, known_ability: str | None
) -> bool:
    """Whether ``species_id`` (or ``forme_id``) can alter ``move_id``'s priority bracket via its ability."""
    move = load_moves().get(move_id) or {}
    category = move.get("category")
    known = to_id(known_ability) if known_ability else None
    if known:
        possible: frozenset[str] = frozenset({known})
    else:
        ab_map = _species_ability_sets()
        possible = ab_map.get(forme_id or "") or ab_map.get(species_id) or frozenset()
    if not possible:
        return category == "Status"
    if category == "Status":
        return bool(possible & _PRIORITY_STATUS_ABILITIES)
    if to_id(move.get("type")) == "flying" and "galewings" in possible:
        return True
    if (move.get("flags") or {}).get("heal") and "triage" in possible:
        return True
    return False


@dataclass
class TurnMemory:
    turn: int
    our_active: tuple[str, ...]
    opponent_active: tuple[str, ...]
    our_hp: dict[str, float]
    opponent_hp: dict[str, float]
    weather: tuple[str, ...]
    chosen_order: str | None = None
    trick_room: bool = False
    opponent_tailwind: bool = False
    our_effective_speed: dict[str, float] = field(default_factory=dict)
    our_states: dict[str, Any] = field(default_factory=dict)
    opponent_status: dict[str, str | None] = field(default_factory=dict)
    opponent_item: dict[str, str | None] = field(default_factory=dict)
    opponent_ability: dict[str, str | None] = field(default_factory=dict)
    terrain: str | None = None
    our_screens: frozenset[str] = frozenset()
    opponent_boosts: dict[str, dict[str, int]] = field(default_factory=dict)
    opponent_screens: frozenset[str] = frozenset()
    our_tailwind: bool = False


def _revealed_base_ability(message: list[object]) -> str | None:
    """The BASE ability a `-ability` line reveals, or None when it only shows a change.

    A plain `-ability|mon|Intimidate` is the Pokemon's own ability. `[from] move: Worry
    Seed` / Entrainment / Simple Beam lines show the NEW ability (temporary, gone on switch-out)
    and carry the OLD, real one as the next field; `[from] ability: Trace` shows the copied
    ability and reveals Trace itself.
    """

    from vgc.poke_env_compat import fix_enabled

    tags = [str(part) for part in message[4:]]
    if not fix_enabled("memory_ability_changes"):
        return to_id(str(message[3])) or "unknown"
    if any(tag.startswith("[from] move:") for tag in tags):
        old = tags[0] if tags and not tags[0].startswith("[") else ""
        return to_id(old) or None
    if any(tag.startswith("[from] ability: Trace") for tag in tags):
        return "trace"
    if any(tag.startswith("[from] ability:") for tag in tags):
        # Receiver / Power of Alchemy: `-ability|MON|NEW|OLD|[from] ability: Receiver|[of] ALLY`
        old = tags[0] if tags and not tags[0].startswith("[") else ""
        return to_id(old) or None
    return to_id(str(message[3])) or "unknown"


@dataclass
class BattleMemory:
    """Facts accumulated over one Showdown room, owned by one ``VgcPlayer``."""

    battle_tag: str
    our_role: str | None = None
    current_turn: int = 0
    turns: list[TurnMemory] = field(default_factory=list)
    opponent_moves: dict[str, Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    opponent_targets: Counter[str] = field(default_factory=Counter)
    opponent_switches: Counter[str] = field(default_factory=Counter)
    opponent_protects: Counter[str] = field(default_factory=Counter)
    our_orders: list[tuple[int, str]] = field(default_factory=list)
    initial_win_con: str | None = None
    current_win_con: str | None = None
    initial_primary_threat: str | None = None
    current_primary_threat: str | None = None
    plan_breakers: frozenset[str] = frozenset()
    plan_changes: list[dict[str, object]] = field(default_factory=list)
    speed_observations: list[SpeedObservation] = field(default_factory=list)
    damage_observations: list[DamageObservation] = field(default_factory=list)
    defensive_damage_observations: list[DefensiveDamageObservation] = field(default_factory=list)
    opponent_items: dict[str, str] = field(default_factory=dict)
    opponent_abilities: dict[str, str] = field(default_factory=dict)
    # Strictly public reveals of OUR OWN team (used so search's simulated opponent sees
    # only what a real opponent has actually observed on the public battle log).
    our_revealed_items: dict[str, str] = field(default_factory=dict)
    our_revealed_abilities: dict[str, str] = field(default_factory=dict)
    our_revealed_moves: dict[str, Counter[str]] = field(
        default_factory=lambda: defaultdict(Counter)
    )
    our_appeared: set[str] = field(default_factory=set)
    # Species currently transformed (Ditto): an ability shown meanwhile is the TARGET's.
    _transformed_species: set[str] = field(default_factory=set)
    # (side, species or name) -> the move Disable shut off. poke-env keeps the Disable
    # effect but drops the move from `|-start|...|Disable|Move`; the exact mirror needs it.
    # Deliberately NOT in `summary()` (that feeds the search's randomness key).
    disabled_moves: dict[tuple[str, str], str] = field(default_factory=dict)
    # (role, species) of Pokemon that lost or consumed their item since they last came in.
    # Showdown ends Unburden when its holder switches out, so only a loss during the CURRENT
    # stint (cleared on the next switch-in) makes it active. Public protocol only.
    _lost_item_this_stint: set[tuple[str, str]] = field(default_factory=set, repr=False)
    _stint_ident_species: dict[str, str] = field(default_factory=dict, repr=False)
    # (role, species) whose `-mustrecharge` has not yet been spent by `cant|recharge` or ended
    # by a switch. poke-env never clears its `must_recharge` flag on `cant|X|recharge`.
    _recharging: set[tuple[str, str]] = field(default_factory=set, repr=False)
    # Public history the exact mirror re-injects (never part of `summary()`): which Pokemon
    # (role, nickname) have taken a move action since they last switched in, the turn each side
    # last lost a Pokemon, and the last move anyone used.
    _acted: set[tuple[str, str]] = field(default_factory=set, repr=False)
    _fainted_turn: dict[str, int] = field(default_factory=dict, repr=False)
    # Faint EVENTS per side (Showdown's `side.totalFainted`): a Pokemon revived by Revival
    # Blessing and fainting again counts twice, which currently-fainted counting misses.
    _faint_count: dict[str, int] = field(default_factory=dict, repr=False)
    last_move_used: str | None = None
    # (role, nickname) -> Mega forme id from `|detailschange|...|Meganium-Mega`. poke-env only
    # reveals a Mega through the forme's ability, which it does not know for every Champions
    # Mega (Mega Sol), so the snapshot would keep the base forme.
    _mega_formes: dict[tuple[str, str], str] = field(default_factory=dict, repr=False)
    # (role, nickname) -> (turn, move id) of the last Outrage-family move it used this stint.
    _locking_use: dict[tuple[str, str], tuple[int, str]] = field(default_factory=dict, repr=False)
    # (role, nickname) -> turn number when the current active stint began (tracks `active_turns`).
    _stint_start_turn: dict[tuple[str, str], int] = field(default_factory=dict, repr=False)
    # (role, nickname) -> moves it chose (PP deducted) since it switched in: Showdown's
    # `moveSlot.used`, which Champions' Last Resort reads to enable itself.
    _used_this_stint: dict[tuple[str, str], set[str]] = field(default_factory=dict, repr=False)
    # (role, nickname) -> species it transformed into this stint (Transform / Imposter).
    _transform_target: dict[tuple[str, str], str] = field(default_factory=dict, repr=False)
    _last_move_actor_key: tuple[str, str] | None = field(default=None, repr=False)
    _ident_species: dict[str, str] = field(default_factory=dict, repr=False)
    _turn_actions: list[tuple[str, str, int]] = field(default_factory=list, repr=False)
    _last_move: tuple[str, str, str] | None = field(default=None, repr=False)
    _protocol_hp: dict[tuple[str, str], float] = field(default_factory=dict, repr=False)
    _damage_buffer: list[DamageObservation] = field(default_factory=list, repr=False)
    _defensive_buffer: list[DefensiveDamageObservation] = field(default_factory=list, repr=False)
    _pending_crit_targets: set[tuple[str, str]] = field(default_factory=set, repr=False)
    # Public universal item-deduction evidence (never leaks hidden info; excluded from summary()):
    opponent_multi_move_stint: set[str] = field(default_factory=set, repr=False)
    opponent_no_lifeorb_recoil: set[str] = field(default_factory=set, repr=False)
    opponent_no_leftovers_upkeep: set[str] = field(default_factory=set, repr=False)
    opponent_survived_half_hp_no_berry: set[str] = field(default_factory=set, repr=False)
    _opponent_stint_distinct_moves: dict[tuple[str, str], set[str]] = field(
        default_factory=dict, repr=False
    )
    _opponent_item_swapped_stint: set[tuple[str, str]] = field(default_factory=set, repr=False)
    _opponent_heal_block: set[str] = field(default_factory=set, repr=False)
    _opponent_healed_leftovers_this_turn: set[str] = field(default_factory=set, repr=False)
    _opponent_upkeep_occurred: bool = field(default=False, repr=False)
    _active_opponent_species: set[str] = field(default_factory=set, repr=False)
    _pending_lifeorb_attacker: tuple[tuple[str, str], str] | None = field(
        default=None, repr=False
    )
    _pending_lifeorb_armed: bool = field(default=False, repr=False)
    _pending_sitrus_species: set[str] = field(default_factory=set, repr=False)

    @property
    def opponent_role(self) -> str | None:
        if self.our_role == "p1":
            return "p2"
        if self.our_role == "p2":
            return "p1"
        return None

    def observe_protocol(self, split_messages: Iterable[Iterable[object]]) -> None:
        """Consume poke-env's already-split Showdown protocol messages.

        This is deliberately tolerant: malformed or unfamiliar protocol lines are
        ignored because memory must never become a battle-failing dependency.
        """

        for raw in split_messages:
            message = list(raw)
            if len(message) < 2:
                continue
            kind = str(message[1])
            if kind not in {"-ability", "ability", "-item", "item", "-enditem", "turn", "upkeep"}:
                self._observe_public_source_tags(message)
            if kind in {"turn", "upkeep"}:
                self._finalize_damage_buffer()
                self._finalize_defensive_buffer()
                self._flush_pending_item_checks()
                if kind == "upkeep":
                    self._opponent_upkeep_occurred = True
                if kind == "turn" and len(message) > 2:
                    if self._opponent_upkeep_occurred and self.current_turn >= 1:
                        for opp_sp in list(self._active_opponent_species):
                            hp_frac = self._protocol_hp.get((self.opponent_role or "", opp_sp))
                            if (
                                hp_frac is not None
                                and 0.0 < hp_frac < 0.99
                                and opp_sp not in self._opponent_heal_block
                                and opp_sp not in self._opponent_healed_leftovers_this_turn
                                and opp_sp not in self.opponent_items
                            ):
                                self.opponent_no_leftovers_upkeep.add(opp_sp)
                    self._opponent_healed_leftovers_this_turn.clear()
                    self._opponent_upkeep_occurred = False
                    try:
                        self.current_turn = int(message[2])
                    except (TypeError, ValueError):
                        pass
                    self._turn_actions.clear()
                    self._last_move = None
                continue
            if kind == "move" and len(message) > 3:
                self._finalize_damage_buffer()
                self._finalize_defensive_buffer()
                self._flush_pending_item_checks()
                actor_role = _side(message[2])
                actor_name_key = (actor_role, to_id(_display_name(message[2]))) if actor_role else None
                self._last_move_actor_key = actor_name_key
                is_external_move = any(str(part).startswith("[from]") for part in message[4:])
                if actor_name_key:
                    self._acted.add(actor_name_key)
                    if to_id(message[3]) and not is_external_move:
                        self._used_this_stint.setdefault(actor_name_key, set()).add(
                            to_id(message[3])
                        )
                if to_id(message[3]):
                    self.last_move_used = to_id(message[3])
                    if actor_name_key and to_id(message[3]) in LOCKING_MOVES:
                        self._locking_use[actor_name_key] = (
                            self.current_turn,
                            to_id(message[3]),
                        )
                actor = self._species_for_ident(message[2])
                move_id = to_id(message[3]) or "unknown"
                self._last_move = (actor_role or "", actor, move_id)
                self._observe_action_order(actor_role, actor, move_id)
                if (
                    actor_role == self.opponent_role
                    and actor not in self._transformed_species
                    and not is_external_move
                    and move_id not in ("", "unknown", "struggle")
                ):
                    if actor_name_key is not None and actor_name_key not in self._opponent_item_swapped_stint:
                        seen_mv = self._opponent_stint_distinct_moves.setdefault(actor_name_key, set())
                        seen_mv.add(move_id)
                        if len(seen_mv) >= 2:
                            self.opponent_multi_move_stint.add(actor)
                    try:
                        mv_cat = (load_moves().get(move_id) or {}).get("category")
                    except (AttributeError, KeyError, TypeError, ValueError):
                        mv_cat = None
                    if mv_cat in ("Physical", "Special") and actor not in self.opponent_items and actor_name_key is not None:
                        self._pending_lifeorb_attacker = (actor_name_key, actor)
                        self._pending_lifeorb_armed = False
                if actor not in self._transformed_species:
                    if self.opponent_role is not None and actor_role == self.opponent_role:
                        self.opponent_moves[actor][move_id] += 1
                        if move_id in {"protect", "detect", "kingsshield", "spikyshield"}:
                            self.opponent_protects[actor] += 1
                        if len(message) > 4 and _side(message[4]) == self.our_role:
                            target = self._species_for_ident(message[4])
                            self.opponent_targets[target] += 1
                    elif self.our_role is not None and actor_role == self.our_role:
                        self.our_revealed_moves[actor][move_id] += 1
                continue
            if kind in {"-miss", "-immune", "-fail"} or (
                kind == "-activate"
                and len(message) > 3
                and to_id(str(message[3]).split(":", 1)[-1])
                in {
                    "protect",
                    "detect",
                    "spikyshield",
                    "kingsshield",
                    "banefulbunker",
                    "obstruct",
                    "silktrap",
                    "burningbulwark",
                }
            ):
                # An Outrage-family move that missed, was blocked by Protect, or hit an
                # immunity does NOT lock the user in on the next turn.
                if (
                    self._last_move is not None
                    and self._last_move[2] in LOCKING_MOVES
                    and self._last_move_actor_key is not None
                ):
                    self._locking_use.pop(self._last_move_actor_key, None)
                continue
            if kind == "-transform" and len(message) > 3:
                self._transformed_species.add(self._species_for_ident(message[2]))
                user_role = _side(message[2])
                if user_role:
                    self._transform_target[(user_role, to_id(_display_name(message[2])))] = (
                        self._species_for_ident(message[3])
                    )
                continue
            if kind in {"-ability", "ability"} and len(message) > 3:
                ab_role = _side(message[2])
                ab_species = self._species_for_ident(message[2])
                if ab_species not in self._transformed_species:
                    revealed = _revealed_base_ability(message)
                    if revealed:
                        if ab_role == self.opponent_role:
                            self.opponent_abilities[ab_species] = revealed
                        elif ab_role == self.our_role:
                            self.our_revealed_abilities[ab_species] = revealed
                continue
            if kind in {"-item", "item"} and len(message) > 3:
                it_role = _side(message[2])
                it_id = to_id(message[3]) or "unknown"
                if any("[from]" in str(part) for part in message[4:]):
                    if it_role == self.opponent_role:
                        self._opponent_item_swapped_stint.add(
                            (it_role, to_id(_display_name(message[2])))
                        )
                        self._pending_lifeorb_attacker = None
                if it_role == self.opponent_role:
                    self.opponent_items[self._species_for_ident(message[2])] = it_id
                elif it_role == self.our_role:
                    self.our_revealed_items[self._species_for_ident(message[2])] = it_id
                continue
            if kind == "cant" and len(message) > 2:
                cant_role = _side(message[2])
                if cant_role:
                    self._acted.add((cant_role, to_id(_display_name(message[2]))))
            if kind == "-mega" and len(message) > 4:
                mega_it_role = _side(message[2])
                stone = to_id(message[4])
                if stone:
                    if mega_it_role == self.opponent_role:
                        self.opponent_items[self._species_for_ident(message[2])] = stone
                    elif mega_it_role == self.our_role:
                        self.our_revealed_items[self._species_for_ident(message[2])] = stone
                continue
            if kind == "detailschange" and len(message) > 3:
                mega_role = _side(message[2])
                forme = to_id(str(message[3]).split(",", 1)[0])
                forme_entry = load_species().get(forme) or {}
                if mega_role and str(forme_entry.get("forme") or "").startswith("Mega"):
                    sp_key = self._species_for_ident(message[2])
                    nick_key = to_id(_display_name(message[2]))
                    self._mega_formes[(mega_role, sp_key)] = forme
                    if nick_key:
                        self._mega_formes[(mega_role, nick_key)] = forme
                    mega_ab = to_id((forme_entry.get("abilities") or {}).get("0")) or None
                    if mega_role == self.opponent_role and mega_ab:
                        self.opponent_abilities[sp_key] = mega_ab
                    if self.turns and self.turns[-1].turn == self.current_turn:
                        snapshot = self.turns[-1]
                        if mega_role == self.opponent_role and mega_ab:
                            snapshot.opponent_ability[sp_key] = mega_ab
                        elif mega_role == self.our_role and sp_key in snapshot.our_states:
                            from vgc.evaluator import field_effective_speed

                            new_state = replace(
                                snapshot.our_states[sp_key],
                                species_id=forme,
                                ability=mega_ab or snapshot.our_states[sp_key].ability,
                            )
                            snapshot.our_states[sp_key] = new_state
                            snapshot.our_effective_speed[sp_key] = field_effective_speed(
                                new_state,
                                weather=snapshot.weather[0] if snapshot.weather else None,
                                tailwind=snapshot.our_tailwind,
                                terrain=snapshot.terrain,
                            )
                    elif mega_role == self.our_role and mega_ab:
                        self.our_revealed_abilities[sp_key] = mega_ab
            if kind == "faint" and len(message) > 2:
                faint_role = _side(message[2])
                if faint_role:
                    self._fainted_turn[faint_role] = self.current_turn
                    self._faint_count[faint_role] = self._faint_count.get(faint_role, 0) + 1
                    if faint_role == self.opponent_role:
                        faint_sp = self._species_for_ident(message[2])
                        self._active_opponent_species.discard(faint_sp)
                        self._pending_sitrus_species.discard(faint_sp)
                        self._protocol_hp[(faint_role, faint_sp)] = 0.0
                        if (
                            self._pending_lifeorb_attacker is not None
                            and self._pending_lifeorb_attacker[1] == faint_sp
                        ):
                            self._pending_lifeorb_attacker = None
                            self._pending_lifeorb_armed = False
                continue
            if kind == "-mustrecharge" and len(message) > 2:
                role = _side(message[2])
                if role:
                    self._recharging.add((role, self._stint_species(message[2])))
                continue
            if kind == "cant" and len(message) > 3 and to_id(message[3]) == "recharge":
                role = _side(message[2])
                if role:
                    self._recharging.discard((role, self._stint_species(message[2])))
                continue
            if kind == "-enditem" and len(message) > 3:
                stint_role = _side(message[2])
                if stint_role:
                    self._lost_item_this_stint.add(
                        (stint_role, self._stint_species(message[2]))
                    )
                if _side(message[2]) == self.opponent_role:
                    end_sp = self._species_for_ident(message[2])
                    self._pending_sitrus_species.discard(end_sp)
                    if (
                        self._pending_lifeorb_attacker is not None
                        and self._pending_lifeorb_attacker[1] == end_sp
                    ):
                        self._pending_lifeorb_attacker = None
                        self._pending_lifeorb_armed = False
                    # Keep the revealed original item as knowledge even after consumption.
                    self.opponent_items.setdefault(
                        end_sp, to_id(message[3]) or "unknown"
                    )
                elif _side(message[2]) == self.our_role:
                    self.our_revealed_items.setdefault(
                        self._species_for_ident(message[2]), to_id(message[3]) or "unknown"
                    )
                continue
            if kind == "-start" and len(message) > 3 and to_id(message[3]) == "healblock":
                if _side(message[2]) == self.opponent_role:
                    self._opponent_heal_block.add(self._species_for_ident(message[2]))
                continue
            if kind == "-start" and len(message) > 4 and to_id(message[3]) == "disable":
                role = _side(message[2])
                move_id = to_id(message[4])
                if role and move_id:
                    self.disabled_moves[(role, self._species_for_ident(message[2]))] = move_id
                continue
            if kind == "-end" and len(message) > 3 and to_id(message[3]) == "healblock":
                if _side(message[2]) == self.opponent_role:
                    self._opponent_heal_block.discard(self._species_for_ident(message[2]))
                continue
            if kind == "-end" and len(message) > 3 and to_id(message[3]) == "disable":
                role = _side(message[2])
                if role:
                    self._forget_disable(
                        role, self._species_for_ident(message[2]), _display_name(message[2])
                    )
                continue
            if kind == "-crit" and len(message) > 2:
                target_role = _side(message[2])
                if target_role in {self.our_role, self.opponent_role}:
                    self._pending_crit_targets.add(
                        (target_role or "", self._species_for_ident(message[2]))
                    )
                continue
            if kind == "-heal" and len(message) > 3:
                if _side(message[2]) == self.opponent_role:
                    h_sp = self._species_for_ident(message[2])
                    h_frac = self._hp_fraction(message[3])
                    if h_frac is not None:
                        self._protocol_hp[(self.opponent_role or "", h_sp)] = h_frac
                    self._pending_sitrus_species.discard(h_sp)
                    if any("[from] item: leftovers" in str(p).lower() for p in message[4:]):
                        self._opponent_healed_leftovers_this_turn.add(h_sp)
                else:
                    self._track_our_hp(message)
                continue
            if kind == "-damage" and len(message) > 3:
                self._observe_damage(message)
                continue
            if kind in {"switch", "drag", "replace"} and len(message) > 2:
                stint_role = _side(message[2])
                if stint_role:
                    details = message[3] if len(message) > 3 else _display_name(message[2])
                    stint_species = to_id(str(details).split(",", 1)[0]) or "unknown"
                    self._stint_ident_species[str(message[2])] = stint_species
                    # A fresh stint: the previous one's Unburden volatile is gone.
                    self._lost_item_this_stint.discard((stint_role, stint_species))
                    self._recharging.discard((stint_role, stint_species))
                    self._acted.discard((stint_role, to_id(_display_name(message[2]))))
                    self._locking_use.pop((stint_role, to_id(_display_name(message[2]))), None)
                    # Disable ends when its holder leaves the field, so a record from an
                    # earlier stint must never describe this one. It may be keyed by the
                    # base forme, the Mega forme or the nickname, depending on what the
                    # ident mapped to when the Disable started.
                    self._forget_disable(stint_role, stint_species, _display_name(message[2]))
                    if kind in {"switch", "drag"}:
                        nkey = (stint_role, to_id(_display_name(message[2])))
                        self._used_this_stint.pop(nkey, None)
                        self._transform_target.pop(nkey, None)
                        self._stint_start_turn[nkey] = self.current_turn
                        if stint_role == self.opponent_role:
                            self._opponent_stint_distinct_moves.pop(nkey, None)
                            self._opponent_item_swapped_stint.discard(nkey)
                            self._opponent_heal_block.discard(stint_species)
                            self._pending_sitrus_species.discard(stint_species)
                            if (
                                self._pending_lifeorb_attacker is not None
                                and self._pending_lifeorb_attacker[0] == nkey
                            ):
                                self._pending_lifeorb_attacker = None
                                self._pending_lifeorb_armed = False
                if _side(message[2]) == self.opponent_role:
                    self._transformed_species.discard(self._species_for_ident(message[2]))
                    species_text = message[3] if len(message) > 3 else _display_name(message[2])
                    species = to_id(str(species_text).split(",", 1)[0]) or "unknown"
                    self._ident_species[str(message[2])] = species
                    self._active_opponent_species.add(species)
                    hp_frac = self._hp_fraction(message[4]) if len(message) > 4 else None
                    if hp_frac is not None:
                        self._protocol_hp[(self.opponent_role or "", species)] = hp_frac
                    self.opponent_switches[species] += 1
                elif _side(message[2]) == self.our_role:
                    self._transformed_species.discard(self._species_for_ident(message[2]))
                    species_text = message[3] if len(message) > 3 else _display_name(message[2])
                    species = to_id(str(species_text).split(",", 1)[0]) or "unknown"
                    self._ident_species[str(message[2])] = species
                    self.our_appeared.add(species)

    def _observe_public_source_tags(self, message: list[object]) -> None:
        """Record public `[from] ability:` / `[from] item:` reveals for both sides."""
        if len(message) < 4:
            return
        tag = str(message[1] or "")
        subject_ident = str(message[2] or "")
        from_ability: str | None = None
        from_item: str | None = None
        of_ident: str | None = None
        for part in message[3:]:
            text = str(part or "")
            if text.startswith("[from] ability:"):
                from_ability = to_id(text.split(":", 1)[1])
            elif text.startswith("[from] item:"):
                from_item = to_id(text.split(":", 1)[1])
            elif text.startswith("[of] "):
                of_ident = text[5:].strip()
        if not from_ability and not from_item:
            return

        if from_ability:
            if tag == "-heal":
                # `[of]` is the attacker whose move was absorbed (Volt/Water Absorb),
                # except Hospitality where `[of]` is the healer.
                ability_owner: str | None = (
                    of_ident
                    if (of_ident is not None and from_ability == "hospitality")
                    else subject_ident
                )
            elif tag == "-enditem" and from_ability in ("pickpocket", "magician"):
                ability_owner = None
            elif tag == "-item" and from_ability != "frisk":
                ability_owner = subject_ident
            else:
                ability_owner = of_ident if of_ident is not None else subject_ident
            if ability_owner:
                role = _side(ability_owner)
                if role in {self.our_role, self.opponent_role}:
                    species = self._species_for_ident(ability_owner)
                    if species and species != "unknown" and species not in self._transformed_species:
                        if role == self.our_role:
                            self.our_revealed_abilities.setdefault(species, from_ability)
                        elif role == self.opponent_role:
                            self.opponent_abilities.setdefault(species, from_ability)

        if from_item:
            item_owner = of_ident if (tag == "-damage" and of_ident is not None) else subject_ident
            if tag == "-damage" and from_item == "lifeorb":
                if (
                    self._pending_lifeorb_attacker is not None
                    and self._pending_lifeorb_attacker[1] == self._species_for_ident(item_owner)
                ):
                    self._pending_lifeorb_attacker = None
                    self._pending_lifeorb_armed = False
            role = _side(item_owner)
            if role in {self.our_role, self.opponent_role}:
                species = self._species_for_ident(item_owner)
                if species and species != "unknown":
                    if role == self.our_role:
                        self.our_revealed_items.setdefault(species, from_item)
                    elif role == self.opponent_role:
                        self.opponent_items.setdefault(species, from_item)

    def _flush_pending_item_checks(self) -> None:
        if self._pending_lifeorb_attacker is not None and self._pending_lifeorb_armed:
            _key, lo_sp = self._pending_lifeorb_attacker
            if lo_sp not in self.opponent_items:
                self.opponent_no_lifeorb_recoil.add(lo_sp)
        self._pending_lifeorb_attacker = None
        self._pending_lifeorb_armed = False
        if self._pending_sitrus_species:
            for sit_sp in list(self._pending_sitrus_species):
                if sit_sp not in self.opponent_items:
                    self.opponent_survived_half_hp_no_berry.add(sit_sp)
            self._pending_sitrus_species.clear()

    def locked_move(self, role: str | None, name: str | None, turn: int) -> str | None:
        """The Outrage-family move ``name`` used last turn (so it is locked into it now)."""

        entry = self._locking_use.get((role or "", to_id(name))) if role else None
        return entry[1] if entry and entry[0] == turn - 1 else None

    def active_turns(self, role: str | None, name: str | None, current_turn: int) -> int:
        """Number of turns the current active stint of ``name`` has lasted (minimum 1)."""

        start = self._stint_start_turn.get((role or "", to_id(name))) if role else None
        if start is None:
            return 1
        # Turn 0 switch-in (lead) -> on Turn 1, `active_turns == 1` (not 2).
        if start <= 0:
            return max(1, int(current_turn))
        return max(1, int(current_turn) - int(start) + 1)

    def transform_target(self, role: str | None, name: str | None) -> str | None:
        """Species ``name`` transformed into since it last switched in, if any."""

        return self._transform_target.get((role, to_id(name))) if role else None

    def used_this_stint(self, role: str | None, name: str | None) -> frozenset[str]:
        """Moves ``name`` chose since it last switched in (Showdown's `moveSlot.used`)."""

        if not role:
            return frozenset()
        return frozenset(self._used_this_stint.get((role, to_id(name)), ()))

    def mega_forme(self, role: str | None, name: str | None) -> str | None:
        """The Mega forme ``name`` evolved into, from the public `detailschange` line."""

        return self._mega_formes.get((role or "", to_id(name))) if role else None

    def has_acted(self, role: str | None, name: str | None) -> bool:
        """Has ``name`` taken a move action since it last switched in (public protocol only)?"""

        return bool(role) and (role, to_id(name)) in self._acted

    def faint_count(self, role: str | None) -> int:
        """How many times a ``role`` Pokemon fainted this battle (Last Respects' count)."""

        return self._faint_count.get(role, 0) if role else 0

    def lost_pokemon_last_turn(self, role: str | None, turn: int) -> bool:
        """Did ``role`` lose a Pokemon during the turn before ``turn``?"""

        return bool(role) and self._fainted_turn.get(role) == turn - 1

    def recharge_pending(self, role: str | None, species_id: str | None) -> bool:
        """Is ``role``'s ``species_id`` still owing the recharge turn of a Hyper Beam-style move?"""

        return bool(role) and (role, to_id(species_id)) in self._recharging

    def _stint_species(self, token: object) -> str:
        raw = str(token or "")
        return self._stint_ident_species.get(raw, to_id(_display_name(raw)) or "unknown")

    def item_lost_this_stint(self, role: str | None, species_id: str | None) -> bool | None:
        """Did the ``role`` side's ``species_id`` lose its item since it last switched in?

        ``None`` when the role is unknown. Used for Unburden (``-enditem`` while active).
        """

        if not role:
            return None
        return (role, to_id(species_id)) in self._lost_item_this_stint

    def _forget_disable(self, role: str, species: str, nickname: object) -> None:
        """Drop every Disable record of one Pokemon (any forme or nickname key)."""

        data = load_species()

        def base(species_id: str) -> str:
            return to_id((data.get(species_id) or {}).get("baseSpecies")) or species_id

        names = {species, base(species), to_id(nickname)}
        for key in [k for k in self.disabled_moves if k[0] == role]:
            if key[1] in names or base(key[1]) == base(species):
                del self.disabled_moves[key]

    def _species_for_ident(self, token: object) -> str:
        raw = str(token or "")
        return self._ident_species.get(raw, to_id(_display_name(raw)) or "unknown")

    @staticmethod
    def _hp_fraction(token: object) -> float | None:
        hp = str(token or "").split(" ", 1)[0]
        if hp == "0":
            return 0.0
        if "/" not in hp:
            return None
        current, maximum = hp.split("/", 1)
        try:
            maximum_value = float(maximum)
            return float(current) / maximum_value if maximum_value > 0 else None
        except ValueError:
            return None

    @staticmethod
    def _damage_was_cut_short(token: object) -> bool:
        """Whether the target ended on 0 or 1 HP, so the damage shown is only a lower bound.

        A knockout shows the HP that was left, not the damage the hit would have done. Focus
        Sash, Sturdy and Endure do the same at 1 HP. Opponents' HP is public in percent, so a
        genuine 1% survivor also counts; that only loses a little information.
        """
        current = str(token or "").split(" ", 1)[0].split("/", 1)[0]
        return current in {"0", "1"}

    def _observe_action_order(self, actor_role: str | None, actor: str, move_id: str) -> None:
        """Record a conservative relative-Speed observation from visible action order."""

        if actor_role not in {self.our_role, self.opponent_role}:
            return
        try:
            move = load_moves().get(move_id) or {}
            if actor in self._transformed_species and move.get("category") == "Status":
                return
            snapshot_now = (
                self.turns[-1]
                if self.turns and self.turns[-1].turn == self.current_turn
                else None
            )
            actor_forme = self.mega_forme(actor_role, actor)
            if actor_role == self.opponent_role:
                known_ab = (
                    (snapshot_now.opponent_ability.get(actor) if snapshot_now else None)
                    or self.opponent_abilities.get(actor)
                )
            else:
                st = snapshot_now.our_states.get(actor) if snapshot_now else None
                known_ab = (
                    to_id(getattr(st, "ability", None))
                    if st is not None
                    else self.our_revealed_abilities.get(actor)
                )
            if _can_have_dynamic_priority(actor, actor_forme, move_id, known_ab):
                return
            priority = int(move.get("priority", 0))
        except (TypeError, ValueError):
            return

        previous = next(
            (
                entry
                for entry in reversed(self._turn_actions)
                if entry[0] != actor_role and entry[2] == priority
            ),
            None,
        )
        self._turn_actions.append((actor_role, actor, priority))
        if previous is None or not self.turns:
            return
        snapshot = self.turns[-1]
        if snapshot.turn != self.current_turn:
            return
        if actor_role == self.opponent_role:
            opponent_species = actor
            our_species = previous[1]
            opponent_was_first = False
        else:
            opponent_species = previous[1]
            our_species = actor
            opponent_was_first = True
        threshold = snapshot.our_effective_speed.get(our_species)
        if threshold is None:
            return
        # Within one priority bracket, faster acts first normally and slower acts first
        # under Trick Room. Inclusive bounds keep random Speed ties possible.
        at_least = opponent_was_first != snapshot.trick_room
        self.speed_observations.append(
            SpeedObservation(
                opponent_species=opponent_species,
                threshold=threshold,
                relation="at_least" if at_least else "at_most",
                weather=snapshot.weather[0] if snapshot.weather else None,
                tailwind=snapshot.opponent_tailwind,
                trick_room=snapshot.trick_room,
                status=snapshot.opponent_status.get(opponent_species),
                item=snapshot.opponent_item.get(opponent_species),
                ability=snapshot.opponent_ability.get(opponent_species),
                opponent_forme=self.mega_forme(self.opponent_role, opponent_species),
            )
        )

    def _spread_target_count(self, move_id: str, hit_count: int) -> int:
        if hit_count <= 1:
            return 1
        move = load_moves().get(move_id) or {}
        return hit_count if move.get("target") in _SPREAD_TARGETS else 1

    def _finalize_damage_buffer(self) -> None:
        if not self._damage_buffer:
            return
        move_id = self._damage_buffer[0].move_id
        num_targets = self._spread_target_count(move_id, len(self._damage_buffer))
        self.damage_observations.extend(
            replace(observation, num_targets=num_targets) for observation in self._damage_buffer
        )
        self._damage_buffer.clear()

    def _finalize_defensive_buffer(self) -> None:
        if not self._defensive_buffer:
            return
        move_id = self._defensive_buffer[0].move_id
        num_targets = self._spread_target_count(move_id, len(self._defensive_buffer))
        self.defensive_damage_observations.extend(
            replace(observation, num_targets=num_targets) for observation in self._defensive_buffer
        )
        self._defensive_buffer.clear()

    def _observe_damage(self, message: list[object]) -> None:
        if any("[from]" in str(part) for part in message[4:]):
            target_role = _side(message[2])
            if target_role == self.opponent_role:
                opp_sp = self._species_for_ident(message[2])
                new_f = self._hp_fraction(message[3])
                if new_f is not None:
                    self._protocol_hp[(target_role or "", opp_sp)] = new_f
                    if 0.0 < new_f <= 0.50 and opp_sp not in self._opponent_heal_block:
                        self._pending_sitrus_species.add(opp_sp)
            else:
                self._track_our_hp(message)
            return
        if self._last_move is None:
            return
        target_role = _side(message[2])
        attacker_role, attacker_species, move_id = self._last_move
        # Read before anything below stores the new value: the hit is the difference.
        hp_before = self._protocol_hp.get(
            (target_role or "", self._species_for_ident(message[2]))
        )
        if target_role == self.opponent_role:
            opp_sp = self._species_for_ident(message[2])
            new_opp_f = self._hp_fraction(message[3])
            if new_opp_f is not None:
                self._protocol_hp[(target_role or "", opp_sp)] = new_opp_f
                if 0.0 < new_opp_f <= 0.50 and opp_sp not in self._opponent_heal_block:
                    self._pending_sitrus_species.add(opp_sp)
        if not self.turns:
            if (
                attacker_role == self.opponent_role
                and target_role == self.our_role
                and self._pending_lifeorb_attacker is not None
                and self._pending_lifeorb_attacker[1] == attacker_species
            ):
                self._pending_lifeorb_armed = True
            return
        if attacker_role == self.our_role and target_role == self.opponent_role:
            self._observe_defensive_damage(
                message, attacker_species, move_id, target_role, hp_before
            )
            return
        if attacker_role != self.opponent_role or target_role != self.our_role:
            return
        target_species = self._species_for_ident(message[2])
        new_fraction = self._hp_fraction(message[3])
        if new_fraction is None:
            return
        key = (target_role or "", target_species)
        old_fraction = hp_before
        if old_fraction is None:
            prior_percent = self.turns[-1].our_hp.get(target_species)
            old_fraction = (prior_percent if prior_percent is not None else 100.0) / 100.0
        self._protocol_hp[key] = new_fraction
        lost = old_fraction - new_fraction
        if (
            lost > 0.0
            and self._pending_lifeorb_attacker is not None
            and self._pending_lifeorb_attacker[1] == attacker_species
        ):
            self._pending_lifeorb_armed = True
        target_state = self.turns[-1].our_states.get(target_species)
        if lost <= 0.0 or target_state is None:
            return
        snapshot = self.turns[-1]
        crit = key in self._pending_crit_targets
        self._pending_crit_targets.discard(key)
        self._damage_buffer.append(
            DamageObservation(
                opponent_species=attacker_species,
                move_id=move_id,
                target_species=target_species,
                damage_fraction=lost,
                target_state=target_state,
                weather=snapshot.weather[0] if snapshot.weather else None,
                terrain=snapshot.terrain,
                screens=snapshot.our_screens,
                item=snapshot.opponent_item.get(attacker_species),
                ability=snapshot.opponent_ability.get(attacker_species),
                crit=crit,
                opponent_forme=self.mega_forme(self.opponent_role, attacker_species),
                at_least=self._damage_was_cut_short(message[3]),
            )
        )

    def _track_our_hp(self, message: list[object]) -> None:
        """Follow our HP through recoil, chip and healing, or the next hit absorbs the change."""
        fraction = self._hp_fraction(message[3])
        if self.our_role and _side(message[2]) == self.our_role and fraction is not None:
            self._protocol_hp[(self.our_role, self._species_for_ident(message[2]))] = fraction

    def _observe_defensive_damage(
        self,
        message: list[object],
        attacker_species: str,
        move_id: str,
        target_role: str | None,
        hp_before: float | None,
    ) -> None:
        target_species = self._species_for_ident(message[2])
        new_fraction = self._hp_fraction(message[3])
        if new_fraction is None:
            return
        key = (target_role or "", target_species)
        old_fraction = hp_before
        if old_fraction is None:
            prior_percent = self.turns[-1].opponent_hp.get(target_species)
            old_fraction = (prior_percent if prior_percent is not None else 100.0) / 100.0
        self._protocol_hp[key] = new_fraction
        lost = old_fraction - new_fraction
        attacker_state = self.turns[-1].our_states.get(attacker_species)
        if lost <= 0.0 or attacker_state is None:
            return
        snapshot = self.turns[-1]
        crit = key in self._pending_crit_targets
        self._pending_crit_targets.discard(key)
        self._defensive_buffer.append(
            DefensiveDamageObservation(
                opponent_species=target_species,
                move_id=move_id,
                attacker_state=attacker_state,
                damage_fraction=lost,
                weather=snapshot.weather[0] if snapshot.weather else None,
                terrain=snapshot.terrain,
                screens=snapshot.opponent_screens,
                item=snapshot.opponent_item.get(target_species),
                ability=snapshot.opponent_ability.get(target_species),
                crit=crit,
                boosts=dict(snapshot.opponent_boosts.get(target_species) or {}),
                status=snapshot.opponent_status.get(target_species),
                hp_fraction_before=old_fraction,
                opponent_forme=self.mega_forme(self.opponent_role, target_species),
                at_least=self._damage_was_cut_short(message[3]),
            )
        )

    def observe_battle(self, battle) -> None:
        """Save one deduplicated live board snapshot for the current decision turn."""

        self._finalize_damage_buffer()
        self._finalize_defensive_buffer()
        self.our_role = self.our_role or getattr(battle, "player_role", None)
        turn = int(getattr(battle, "turn", 0) or self.current_turn or 0)
        self.current_turn = max(self.current_turn, turn)

        def active(side: str) -> list:
            try:
                value = getattr(battle, side, None) or []
            except (AttributeError, TypeError, ValueError):
                value = []
            return [mon for mon in value if mon is not None and not getattr(mon, "fainted", False)]

        ours = active("active_pokemon")
        theirs = active("opponent_active_pokemon")

        def names(mons: list) -> tuple[str, ...]:
            return tuple(to_id(getattr(mon, "species", None)) for mon in mons)

        def hp(mons: list) -> dict[str, float]:
            return {
                to_id(getattr(mon, "species", None)): round(
                    100.0 * float(getattr(mon, "current_hp_fraction", 0.0) or 0.0), 2
                )
                for mon in mons
            }

        our_states: dict[str, Any] = {}
        our_effective_speed: dict[str, float] = {}
        opponent_status: dict[str, str | None] = {}
        opponent_item: dict[str, str | None] = {}
        opponent_ability: dict[str, str | None] = {}
        opponent_boosts: dict[str, dict[str, int]] = {}
        opponent_screens: frozenset[str] = frozenset()
        weather_id: str | None = None
        terrain_id: str | None = None
        trick_room = False
        our_tailwind = False
        opponent_tailwind = False
        our_screens: frozenset[str] = frozenset()
        try:
            from poke_env.battle.field import Field
            from poke_env.battle.side_condition import SideCondition

            from vgc.evaluator import (
                _our_pokemon_state,
                _screens_from,
                _terrain_str,
                _weather_str,
                field_effective_speed,
            )
            from vgc.sets import normalize_item, normalize_status

            weather_id = _weather_str(battle)
            terrain_id = _terrain_str(battle)
            trick_room = Field.TRICK_ROOM in (getattr(battle, "fields", {}) or {})
            our_tailwind = SideCondition.TAILWIND in (
                getattr(battle, "side_conditions", {}) or {}
            )
            opponent_tailwind = SideCondition.TAILWIND in (
                getattr(battle, "opponent_side_conditions", {}) or {}
            )
            our_screens = _screens_from(getattr(battle, "side_conditions", {}) or {})
            opponent_screens = _screens_from(getattr(battle, "opponent_side_conditions", {}) or {})
            for mon in ours:
                species = to_id(getattr(mon, "species", None))
                state = _our_pokemon_state(mon)
                our_states[species] = state
                our_effective_speed[species] = field_effective_speed(
                    state, weather=weather_id, tailwind=our_tailwind, terrain=terrain_id
                )
            for mon in theirs:
                species = to_id(getattr(mon, "species", None))
                opponent_status[species] = normalize_status(getattr(mon, "status", None))
                opponent_item[species] = self.opponent_items.get(
                    species, normalize_item(getattr(mon, "item", None))
                )
                opponent_ability[species] = self.opponent_abilities.get(
                    species, to_id(getattr(mon, "ability", None)) or None
                )
                opponent_boosts[species] = {
                    stat: int(value)
                    for stat, value in (getattr(mon, "boosts", {}) or {}).items()
                    if stat in ("atk", "def", "spa", "spd", "spe", "accuracy", "evasion") and value
                }
        except (AttributeError, KeyError, TypeError, ValueError):
            pass

        for side_name, team in (
            (self.our_role, getattr(battle, "team", None) or {}),
            (self.opponent_role, getattr(battle, "opponent_team", None) or {}),
        ):
            for ident, mon in team.items():
                species = to_id(getattr(mon, "species", None)) or "unknown"
                self._ident_species[str(ident)] = species
                self._protocol_hp[(side_name or "", species)] = float(
                    getattr(mon, "current_hp_fraction", 0.0) or 0.0
                )

        snapshot = TurnMemory(
            turn=turn,
            our_active=names(ours),
            opponent_active=names(theirs),
            our_hp=hp(ours),
            opponent_hp=hp(theirs),
            weather=(weather_id,) if weather_id else (),
            trick_room=trick_room,
            opponent_tailwind=opponent_tailwind,
            our_effective_speed=our_effective_speed,
            our_states=our_states,
            opponent_status=opponent_status,
            opponent_item=opponent_item,
            opponent_ability=opponent_ability,
            terrain=terrain_id,
            our_screens=our_screens,
            opponent_boosts=opponent_boosts,
            opponent_screens=opponent_screens,
            our_tailwind=our_tailwind,
        )
        if self.turns and self.turns[-1].turn == turn:
            previous_choice = self.turns[-1].chosen_order
            snapshot.chosen_order = previous_choice
            self.turns[-1] = snapshot
        else:
            self.turns.append(snapshot)

    def update_strategy(self, gameplan) -> None:
        """Carry the original plan forward and record only material plan changes."""

        if gameplan is None:
            return
        win_con = gameplan.primary_win_con_species
        threat = gameplan.primary_threat_species
        if self.initial_win_con is None:
            self.initial_win_con = win_con
            self.initial_primary_threat = threat
        if self.current_win_con is not None and win_con != self.current_win_con:
            self.plan_changes.append(
                {
                    "turn": self.current_turn,
                    "from": self.current_win_con,
                    "to": win_con,
                    "reason": "previous plan no longer best or available",
                }
            )
        self.current_win_con = win_con
        self.current_primary_threat = threat
        self.plan_breakers = gameplan.plan_breakers

    def record_choice(self, turn: int, order: str) -> None:
        if cancelled():  # a decision that missed its clock deadline was never sent
            return
        if not self.our_orders or self.our_orders[-1] != (turn, order):
            self.our_orders.append((turn, order))
        if self.turns and self.turns[-1].turn == turn:
            self.turns[-1].chosen_order = order

    def target_bias(self, species_id: str) -> float:
        """Observed share of opponent single-target moves aimed at ``species_id``."""

        total = sum(self.opponent_targets.values())
        return self.opponent_targets[to_id(species_id)] / total if total else 0.0

    def move_frequency(self, move_id: str) -> float:
        """Share of all observed opponent moves matching ``move_id``."""

        total = sum(sum(counts.values()) for counts in self.opponent_moves.values())
        count = sum(counts[to_id(move_id)] for counts in self.opponent_moves.values())
        return count / total if total else 0.0

    def summary(self) -> dict[str, object]:
        return {
            "turns_observed": len(self.turns),
            "initial_win_con": self.initial_win_con,
            "current_win_con": self.current_win_con,
            "initial_primary_threat": self.initial_primary_threat,
            "current_primary_threat": self.current_primary_threat,
            "plan_breakers": sorted(self.plan_breakers),
            "plan_changes": list(self.plan_changes),
            "opponent_moves": {
                actor: dict(counts) for actor, counts in sorted(self.opponent_moves.items())
            },
            "opponent_targets": dict(self.opponent_targets),
            "opponent_switches": dict(self.opponent_switches),
            "opponent_protects": dict(self.opponent_protects),
            "our_orders": [{"turn": turn, "order": order} for turn, order in self.our_orders],
            "speed_observations": [
                {
                    "species": entry.opponent_species,
                    "relation": entry.relation,
                    "threshold": entry.threshold,
                }
                for entry in self.speed_observations
            ],
            "damage_observations": [
                {
                    "species": entry.opponent_species,
                    "move": entry.move_id,
                    "damage_fraction": entry.damage_fraction,
                }
                for entry in self.damage_observations
            ],
        }
