#!/usr/bin/env python3
"""Test v5 separation and hidden-information invariance on simulator logs."""

from __future__ import annotations

import json

import numpy as np
import pikapro
from pikapro import rl

from vgc.damage import to_id
from vgc.rl.public_history import (
    HISTORY_GLOBAL_WIDTH,
    HISTORY_MON_WIDTH,
    LAST_ELIGIBLE_MOVE,
    ORDER_START,
    OUTCOME_START,
    V5_OBS_SIZE,
    PublicHistory,
    VisibleOutcome,
    encode_public_history,
)

if __package__:
    from . import check_v4_information_aliases as v4
else:
    import check_v4_information_aliases as v4

FOE_TEAM = v4.FOE_TEAM
OWN_TEAM = v4.OWN_TEAM
FORMAT = v4.FORMAT
V4_SIZE = v4.V4_SIZE
WEATHER_TURNS_COL = v4.WEATHER_TURNS_COL


def _views(battle: pikapro.Battle, team: str, side: int = 0) -> np.ndarray:
    role = f"p{side + 1}"
    visible = battle.log(role)
    channel = rl.ChannelSession(FORMAT, observation="rich", team=team, username=role)
    channel.feed_many([*visible, "|request|" + battle.request_json(side)])
    obs = encode_public_history(battle.encode_rich(side), battle.log("spectator"), side)
    np.testing.assert_array_equal(obs, encode_public_history(channel.obs, visible, side))
    assert obs.shape == (V5_OBS_SIZE,)
    return obs


def _active(obs: np.ndarray, *, foe: bool, slot: int) -> np.ndarray:
    rows = obs[: 12 * 95].reshape(12, 95)
    history = obs[V4_SIZE:-HISTORY_GLOBAL_WIDTH].reshape(12, HISTORY_MON_WIDTH)
    first = 6 if foe else 0
    [row] = np.flatnonzero(rows[first : first + 6, 3] == slot)
    return history[first + row]


def check_encore() -> list[str | None]:
    first, second = (v4.leads(OWN_TEAM, FOE_TEAM) for _ in range(2))
    for battle, moves in ((first, (1, 2, 1, 2)), (second, (1, 2, 2, 1))):
        for move in moves:
            battle.submit(0, "move 2, move 1")
            battle.submit(1, f"move {move} 2, move 1")
    v4.assert_same_v4_inputs(
        first, second, OWN_TEAM, [["highhorsepower", "brickbreak"], ["tailwind"], [], [], [], []]
    )
    names = pikapro.names("moves", FORMAT)
    move_ids = [
        int(_active(_views(battle, OWN_TEAM), foe=True, slot=1)[LAST_ELIGIBLE_MOVE])
        for battle in (first, second)
    ]
    assert all(move_ids)
    moves = [to_id(names[move_id - 1]) for move_id in move_ids]
    assert moves == ["brickbreak", "highhorsepower"]
    return moves


def check_previous_failure() -> list[str]:
    foe = FOE_TEAM.replace("IronHead", "StompingTantrum")
    histories = []
    for targets in ((1, 2), (2, 1)):
        battle = pikapro.Battle(
            FORMAT, [OWN_TEAM, foe], seed=(1, 2, 3, 3), players=["p1", "p2"], log=True
        )
        for side in (0, 1):
            battle.submit(side, "team 1234")
        for target in targets:
            battle.submit(0, "move 2, move 1")
            battle.submit(1, f"move 2 {target}, move 1")
        histories.append(battle)
    v4.assert_same_v4_inputs(*histories, OWN_TEAM, [["brickbreak"], ["tailwind"], [], [], [], []])
    rows = [_active(_views(battle, OWN_TEAM), foe=True, slot=1) for battle in histories]
    assert rows[0][LAST_ELIGIBLE_MOVE] == rows[1][LAST_ELIGIBLE_MOVE] != 0
    outcomes = [
        VisibleOutcome(row[OUTCOME_START : OUTCOME_START + len(VisibleOutcome)].argmax())
        for row in rows
    ]
    assert outcomes == [VisibleOutcome.IMMUNE, VisibleOutcome.NO_REPORTED_FAILURE]
    return [outcome.name.lower() for outcome in outcomes]


def check_speed() -> dict[str, int | bool]:
    slow_team = FOE_TEAM.replace("Jolly|,32,,,2,32", "Brave|,32,,,32,2")
    slow_team = slow_team.replace("IronHead", "StompingTantrum")
    fast, slow = v4.leads(OWN_TEAM, FOE_TEAM), v4.leads(OWN_TEAM, slow_team)
    assert fast.log("spectator") == slow.log("spectator")
    np.testing.assert_array_equal(_views(fast, OWN_TEAM), _views(slow, OWN_TEAM))
    for battle in (fast, slow):
        battle.submit(0, "move 4, move 1")
        battle.submit(1, "move 1 2, move 4")
    v4.assert_same_v4_inputs(
        fast, slow, OWN_TEAM, [["highhorsepower"], ["protect"], [], [], [], []]
    )
    fast_row, slow_row = [
        _active(_views(battle, OWN_TEAM), foe=True, slot=1) for battle in (fast, slow)
    ]
    # In the same base-priority bracket Excadrill acts before/after opposing slot b.
    assert fast_row[ORDER_START + 1] == 1
    assert slow_row[ORDER_START + 1] == -1
    opposite_view = _views(fast, FOE_TEAM, side=1)
    np.testing.assert_array_equal(fast_row, _active(opposite_view, foe=False, slot=1))
    return {"equal_before_actions": True, "fast_order": 1, "slow_order": -1}


def check_weather() -> dict[str, float | bool]:
    battles = [
        v4.leads(OWN_TEAM, FOE_TEAM.replace("Pelipper|||KeenEye", f"Pelipper||{item}|Drizzle"))
        for item in ("", "DampRock")
    ]
    for battle in battles:
        for _ in range(3):
            battle.submit(0, "move 2, move 1")
            battle.submit(1, "move 1 2, move 1")
    assert battles[0].log("spectator") == battles[1].log("spectator")
    public = [_views(battle, OWN_TEAM) for battle in battles]
    np.testing.assert_array_equal(*public)
    assert public[0][-1] == 3 / 8
    history = PublicHistory()
    history.observe(battles[0].log("spectator"))
    direct = [battle.encode_state_rich(0) for battle in battles]
    assert direct[0][WEATHER_TURNS_COL] != direct[1][WEATHER_TURNS_COL]
    corrected = [history.correct_search_weather(obs) for obs in direct]
    np.testing.assert_array_equal(*corrected)
    assert corrected[0][WEATHER_TURNS_COL] == public[0][WEATHER_TURNS_COL]
    np.testing.assert_array_equal(history.encode(corrected[0], 0)[V4_SIZE:], public[0][V4_SIZE:])
    return {"equal_public_inputs": True, "elapsed_visible_upkeeps": 3, "scaled_clock": 3 / 8}


def main() -> None:
    print(
        json.dumps(
            {
                "encore_last_eligible_move": check_encore(),
                "previous_failure_outcome": check_previous_failure(),
                "speed_order": check_speed(),
                "hidden_weather_extender": check_weather(),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
