"""Version 5 history features from the visible Showdown event stream."""

from __future__ import annotations

from collections.abc import Iterable
from dataclasses import dataclass, field
from enum import IntEnum
from functools import lru_cache

import numpy as np

from vgc.damage import to_id
from vgc.data import load_moves
from vgc.principles import SELF_PROTECT_MOVES, WIDE_DEFENSE_MOVES

_BOARD_SIZE = 1208
_BOARD_MON_WIDTH = 95
_BOARD_ACTIVE_SLOT = 3
_BOARD_WEATHER_CLOCK = 12 * _BOARD_MON_WIDTH + 2 * 20 + 7
_TEAM_ROWS = 6
_MON_ROWS = 2 * _TEAM_ROWS

LAST_ELIGIBLE_MOVE = 0
LAST_ATTEMPTED_MOVE = 1
OUTCOME_START = 2
TARGET_START = 9
ORDER_START = 13
ACTION_RANK = 17
HISTORY_MON_WIDTH = 18
HISTORY_GLOBAL_WIDTH = 1
HISTORY_OBS_SIZE = _MON_ROWS * HISTORY_MON_WIDTH + HISTORY_GLOBAL_WIDTH
V5_OBS_SIZE = _BOARD_SIZE + HISTORY_OBS_SIZE

_SIDE_POSITIONS = (("p1a", "p1b"), ("p2a", "p2b"))
_POSITIONS = frozenset(pos for side in _SIDE_POSITIONS for pos in side)
_GUARD_ACTIVATIONS = SELF_PROTECT_MOVES | WIDE_DEFENSE_MOVES


class VisibleOutcome(IntEnum):
    """One-hot offsets for public outcomes, defined by the emitted protocol."""

    NO_REPORTED_FAILURE = 0
    FAIL = 1
    MISS = 2
    IMMUNE = 3
    BLOCKED = 4
    PARTIAL = 5
    SKIPPED = 6


_NEGATIVE_OUTCOMES = {
    "-fail": VisibleOutcome.FAIL,
    "-notarget": VisibleOutcome.FAIL,
    "-miss": VisibleOutcome.MISS,
    "-immune": VisibleOutcome.IMMUNE,
    "-block": VisibleOutcome.BLOCKED,
}


# Every message kind that `_observe` (here or in a subclass) can react to. Most of a battle
# log is something else, so skipping it before splitting saves most of the parsing time.
_OBSERVED_KINDS = frozenset(
    {"", "switch", "drag", "faint", "swap", "move", "cant", "upkeep", "turn", "win", "tie"}
    | {"-weather", "-fieldstart", "-fieldend", "-sidestart", "-sideend", "-damage", "-activate"}
    | _NEGATIVE_OUTCOMES.keys()
)


def _position(ident: str) -> str:
    pos = ident.partition(":")[0]
    return pos if pos in _POSITIONS else ""


def _effect(value: str) -> str:
    return to_id(value.split(":", 1)[-1]) or ""


@lru_cache(maxsize=8)
def _move_indices(format_id: str) -> dict[str | None, int]:
    import pikapro

    return {to_id(name): i for i, name in enumerate(pikapro.names("moves", format_id), 1)}


@dataclass
class _Attempt:
    actor: str
    move: str
    targets: set[str] = field(default_factory=set)
    landed: set[str] = field(default_factory=set)
    failures: dict[str, VisibleOutcome] = field(default_factory=dict)
    skipped: bool = False

    @property
    def outcome(self) -> VisibleOutcome:
        if self.skipped:
            return VisibleOutcome.SKIPPED
        if not self.failures:
            return VisibleOutcome.NO_REPORTED_FAILURE
        if self.landed.difference(self.failures):
            return VisibleOutcome.PARTIAL
        return next(iter(self.failures.values()))


@dataclass(eq=False)
class _Stint:
    eligible: str = ""
    attempt: _Attempt | None = None
    rank: int = 0
    order: dict[tuple[_Stint, bool], int] = field(default_factory=dict)


class PublicHistory:
    """Incrementally track the history available through a decision's log prefix.

    Use a replay's public log, `Battle.log("spectator")`, or a single player's
    already-projected Showdown stream. Only recognized public events contribute
    features. A raw simulator split stream also works, using the public variant.
    """

    def __init__(self) -> None:
        self._active: dict[str, _Stint] = {}
        self._attempt: _Attempt | None = None
        self._turn_actors: list[_Stint] = []
        self._turn_moves: dict[_Stint, tuple[str, int, int]] = {}
        self._field_conditions: set[str] = set()
        self._room_epoch = 0
        self._weather = ""
        self.weather_elapsed = 0
        self._split_remaining = 0

    def observe(self, lines: Iterable[str]) -> None:
        """Consume new lines in protocol order, including across chunk boundaries."""
        for line in lines:
            if line.startswith("|split|"):
                self._split_remaining = 2
                continue
            if self._split_remaining:
                self._split_remaining -= 1
                if self._split_remaining:
                    continue
            line = line.rstrip("\r\n")
            if line[:1] != "|":
                continue
            end = line.find("|", 1)
            if (line[1:] if end < 0 else line[1:end]) in _OBSERVED_KINDS:
                self._observe(line.split("|"))

    def _observe(self, parts: list[str]) -> None:
        if len(parts) < 2 or parts[0]:
            return
        kind = parts[1]
        args = parts[2:]
        pos = _position(args[0]) if args else ""

        if kind in {"switch", "drag", "faint"} and pos:
            self._depart(pos)
            if kind != "faint":
                self._attempt = None
                self._active[pos] = _Stint()
        elif kind == "swap" and pos and len(args) >= 2 and args[1] in {"0", "1"}:
            other = pos[:2] + "ab"[int(args[1])]
            if pos != other and pos in self._active and other in self._active:
                self._active[pos], self._active[other] = self._active[other], self._active[pos]
        elif kind in {"move", "cant"}:
            self._attempt = None
            if pos in self._active and len(args) >= 2:
                self._record_action(kind, pos, args[1:])
        elif kind in {"", "upkeep", "turn", "win", "tie"}:
            self._attempt = None
            if kind == "turn":
                self._turn_actors.clear()
                self._turn_moves.clear()
        elif kind == "-weather" and args:
            self._record_weather(args)
        elif kind in {"-fieldstart", "-fieldend"} and args:
            effect = _effect(args[0])
            if kind == "-fieldstart":
                self._field_conditions.add(effect)
            else:
                self._field_conditions.discard(effect)
            if effect == "trickroom":
                self._room_epoch += 1
        elif self._attempt is not None:
            self._record_result(self._attempt, kind, args, pos)

    def _depart(self, pos: str) -> None:
        old = self._active.pop(pos, None)
        if old is None:
            return
        self._turn_moves.pop(old, None)
        for mon in self._active.values():
            for room in (False, True):
                mon.order.pop((old, room), None)

    def _record_action(self, kind: str, pos: str, args: list[str]) -> None:
        mon = self._active[pos]
        if kind == "cant":
            move = _effect(args[1]) if len(args) >= 2 and not args[1].startswith("[") else ""
            mon.attempt = _Attempt(pos, move, skipped=True)
            self._record_rank(mon)
            return

        move = to_id(args[0]) or ""
        attempted = _Attempt(pos, move)
        for arg in args[1:]:
            if target := _position(arg):
                attempted.targets.add(target)
            if arg.startswith("[spread]"):
                attempted.landed.update(
                    target for value in arg[8:].strip().split(",") if (target := _position(value))
                )
        attempted.targets.update(attempted.landed)
        self._attempt = mon.attempt = attempted
        sources = [arg[6:].strip() for arg in args[1:] if arg.startswith("[from]")]
        if any(source != "lockedmove" for source in sources):
            return

        mon.eligible = move
        self._record_rank(mon)
        if mon in self._turn_moves:
            return
        data = load_moves().get(move)
        if data is None:
            return
        priority = int(data["priority"])
        room = "trickroom" in self._field_conditions
        for earlier, (earlier_side, earlier_priority, earlier_epoch) in self._turn_moves.items():
            if (earlier_side, earlier_priority, earlier_epoch) == (
                "p2" if pos.startswith("p1") else "p1",
                priority,
                self._room_epoch,
            ):
                earlier.order[mon, room] = 1
                mon.order[earlier, room] = -1
        self._turn_moves[mon] = (pos[:2], priority, self._room_epoch)

    def _record_rank(self, mon: _Stint) -> None:
        if mon not in self._turn_actors:
            self._turn_actors.append(mon)
        mon.rank = self._turn_actors.index(mon) + 1

    def _record_result(self, attempt: _Attempt, kind: str, args: list[str], pos: str) -> None:
        # Direct damage is public positive evidence. Recoil, ability damage,
        # residual damage and delayed effects can carry a separate [from] tag.
        if kind == "-damage" and pos:
            if pos != attempt.actor and not any(arg.startswith("[from]") for arg in args[2:]):
                attempt.landed.add(pos)
            return

        outcome = _NEGATIVE_OUTCOMES.get(kind)
        if kind == "-activate" and len(args) >= 2:
            effect = _effect(args[1])
            if effect in _GUARD_ACTIVATIONS or effect in self._field_conditions:
                outcome = VisibleOutcome.BLOCKED
        if outcome is None:
            return

        if kind == "-miss":
            if pos != attempt.actor or len(args) < 2:
                return
            pos = _position(args[1])
        elif kind == "-notarget" and not pos:
            pos = attempt.actor
        if pos:
            attempt.failures.setdefault(pos, outcome)
            if pos != attempt.actor:
                attempt.targets.add(pos)

    def _record_weather(self, args: list[str]) -> None:
        weather = to_id(args[0]) or ""
        if weather in {"", "none"}:
            self._weather = ""
            self.weather_elapsed = 0
        elif weather == self._weather and "[upkeep]" in args[1:]:
            self.weather_elapsed += 1
        else:
            self._weather = weather
            self.weather_elapsed = 0

    def correct_search_weather(self, obs: np.ndarray) -> np.ndarray:
        """Return a copy with the legacy weather clock set by the public log.

        Apply to a state-based search observation before appending history. The
        rest of that observation still needs to satisfy the public-view contract.
        """
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (_BOARD_SIZE,):
            raise ValueError(f"expected one rich observation of shape ({_BOARD_SIZE},)")
        corrected = obs.copy()
        elapsed = self.weather_elapsed
        if self._weather:
            remaining = (5 if elapsed < 5 else 8) - elapsed
            corrected[_BOARD_WEATHER_CLOCK] = max(remaining, 0) / 5
        else:
            corrected[_BOARD_WEATHER_CLOCK] = 0
        return corrected

    def encode(self, obs: np.ndarray, side: int, *, format_id: str = "championsvgc") -> np.ndarray:
        """Append the float32 v5 history to one rich observation for seat 0 or 1."""
        if side not in (0, 1):
            raise ValueError("side must be 0 (p1) or 1 (p2)")
        obs = np.asarray(obs, dtype=np.float32)
        if obs.shape != (_BOARD_SIZE,):
            raise ValueError(f"expected one rich observation of shape ({_BOARD_SIZE},)")
        result = np.zeros(V5_OBS_SIZE, dtype=np.float32)
        result[:_BOARD_SIZE] = obs
        history = result[_BOARD_SIZE:-HISTORY_GLOBAL_WIDTH].reshape(_MON_ROWS, HISTORY_MON_WIDTH)
        board = obs[: _MON_ROWS * _BOARD_MON_WIDTH].reshape(_MON_ROWS, _BOARD_MON_WIDTH)
        move_ids = _move_indices(format_id)
        for row, slot in enumerate(board[:, _BOARD_ACTIVE_SLOT].tolist()):
            if slot not in (1, 2):
                continue
            actor_side = side if row < _TEAM_ROWS else 1 - side
            actor_pos = _SIDE_POSITIONS[actor_side][int(slot) - 1]
            mon = self._active.get(actor_pos)
            if mon is not None:
                self._encode_stint(history[row], mon, actor_side, move_ids)
        result[-1] = min(self.weather_elapsed, 8) / 8
        return result

    def _encode_stint(
        self,
        row: np.ndarray,
        mon: _Stint,
        actor_side: int,
        move_ids: dict[str | None, int],
    ) -> None:
        row[LAST_ELIGIBLE_MOVE] = move_ids.get(mon.eligible, 0)
        row[ACTION_RANK] = min(mon.rank, 4) / 4
        for slot, pos in enumerate(_SIDE_POSITIONS[1 - actor_side]):
            foe = self._active.get(pos)
            if foe is not None:
                row[ORDER_START + slot] = mon.order.get((foe, False), 0)
                row[ORDER_START + 2 + slot] = mon.order.get((foe, True), 0)

        if (attempt := mon.attempt) is None:
            return
        row[LAST_ATTEMPTED_MOVE] = move_ids.get(attempt.move, 0)
        row[OUTCOME_START + attempt.outcome] = 1
        for target in attempt.targets:
            if target[:2] == attempt.actor[:2]:
                index = int(target != attempt.actor)
            else:
                index = 2 + "ab".index(target[-1])
            row[TARGET_START + index] = 1


def encode_public_history(
    obs: np.ndarray, lines: Iterable[str], side: int, *, format_id: str = "championsvgc"
) -> np.ndarray:
    """Encode a complete public prefix without keeping a tracker between decisions."""
    history = PublicHistory()
    history.observe(lines)
    return history.encode(obs, side, format_id=format_id)
