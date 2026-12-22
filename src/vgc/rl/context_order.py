"""Public action order indexed by the field conditions at each comparison."""

from __future__ import annotations

import numpy as np

from vgc.rl.public_history import (
    _BOARD_ACTIVE_SLOT,
    _BOARD_MON_WIDTH,
    _MON_ROWS,
    _SIDE_POSITIONS,
    _TEAM_ROWS,
    V5_OBS_SIZE,
    PublicHistory,
    _effect,
    _Stint,
)

CONTEXT_SHAPE = (2, 2, 3, 2)
CONTEXT_OBS_SIZE = V5_OBS_SIZE + 24
_WIND_BITS = {"p1": 1, "p2": 2}


class ContextOrder(PublicHistory):
    """Append observed order under current, own Tailwind on and own Tailwind off.

    Each pair is in own/foe active-slot order. Each scenario returns two signed
    comparisons, in the current and opposite Trick Room states respectively.
    Zero means no observation under that combination of public conditions.
    """

    def __init__(self) -> None:
        super().__init__()
        self._wind = 0
        self._wind_epoch = 0
        self._at_move: dict[_Stint, int] = {}
        self._orders: dict[tuple[_Stint, _Stint, int, bool], int] = {}

    def _observe(self, parts: list[str]) -> None:
        if len(parts) >= 2 and not parts[0]:
            kind = parts[1]
            if kind == "turn":
                self._at_move.clear()
            elif (
                kind in {"-sidestart", "-sideend"}
                and len(parts) >= 4
                and _effect(parts[3]) == "tailwind"
            ):
                bit = _WIND_BITS.get(parts[2].partition(":")[0], 0)
                wind = self._wind | bit if kind == "-sidestart" else self._wind & ~bit
                if wind != self._wind:
                    self._wind_epoch += 1
                    self._wind = wind
        super()._observe(parts)

    def _depart(self, pos: str) -> None:
        old = self._active.get(pos)
        super()._depart(pos)
        if old is not None:
            self._at_move.pop(old, None)
            self._orders = {
                key: result for key, result in self._orders.items() if old not in key[:2]
            }

    def _record_action(self, kind: str, pos: str, args: list[str]) -> None:
        actor = self._active[pos]
        fresh = actor not in self._turn_moves
        super()._record_action(kind, pos, args)
        if not fresh or actor not in self._turn_moves:
            return

        side, priority, room_epoch = self._turn_moves[actor]
        room = "trickroom" in self._field_conditions
        self._at_move[actor] = self._wind_epoch
        for earlier, (other_side, other_priority, other_room_epoch) in self._turn_moves.items():
            if (
                other_side == side
                or (other_priority, other_room_epoch) != (priority, room_epoch)
                or self._at_move[earlier] != self._wind_epoch
            ):
                continue
            if other_side == "p1":
                self._orders[earlier, actor, self._wind, room] = 1
            else:
                self._orders[actor, earlier, self._wind, room] = -1

    def encode(self, obs: np.ndarray, side: int, *, format_id: str = "championsvgc") -> np.ndarray:
        base = super().encode(obs, side, format_id=format_id)
        result = np.zeros(CONTEXT_OBS_SIZE, dtype=np.float32)
        result[:V5_OBS_SIZE] = base
        order = result[V5_OBS_SIZE:].reshape(CONTEXT_SHAPE)

        board = base[: _MON_ROWS * _BOARD_MON_WIDTH].reshape(_MON_ROWS, _BOARD_MON_WIDTH)
        slots = board[:, _BOARD_ACTIVE_SLOT].tolist()
        own_wind = 1 << side
        scenarios = (self._wind, self._wind | own_wind, self._wind & ~own_wind)
        room = "trickroom" in self._field_conditions
        for a, own_pos in enumerate(_SIDE_POSITIONS[side]):
            own = self._active.get(own_pos)
            if own is None or a + 1 not in slots[:_TEAM_ROWS]:
                continue
            for b, foe_pos in enumerate(_SIDE_POSITIONS[1 - side]):
                foe = self._active.get(foe_pos)
                if foe is None or b + 1 not in slots[_TEAM_ROWS:]:
                    continue
                p1, p2 = (own, foe) if side == 0 else (foe, own)
                sign = 1 - 2 * side
                for s, wind in enumerate(scenarios):
                    order[a, b, s, 0] = sign * self._orders.get((p1, p2, wind, room), 0)
                    order[a, b, s, 1] = sign * self._orders.get((p1, p2, wind, not room), 0)
        return result
