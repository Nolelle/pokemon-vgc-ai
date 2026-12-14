"""Verify ordered comparisons remain tied to their public field conditions."""

import numpy as np
import pytest

from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from vgc.rl.context_order import CONTEXT_OBS_SIZE, CONTEXT_SHAPE, ContextOrder
from vgc.rl.public_history import V5_OBS_SIZE, PublicHistory


def _orders(obs):
    return obs[V5_OBS_SIZE:].reshape(CONTEXT_SHAPE)


@pytest.mark.parametrize("slow", [False, True], ids=["fast-excadrill", "slow-excadrill"])
def test_tailwind_expiry_restores_earlier_evidence_for_both_seats(slow):
    foe = FOE_TEAM.replace("Jolly|,32,,,2,32", "Brave|,32,,,32,2") if slow else FOE_TEAM
    battle = leads(OWN_TEAM, foe)
    contexts = [ContextOrder(), ContextOrder()]
    baselines = [PublicHistory(), PublicHistory()]
    seen = [0, 0]
    without_wind = 1 if slow else -1
    for turn in range(1, 7):
        for side in range(2):
            log = battle.log(f"p{side + 1}")
            new = log[seen[side] :]
            seen[side] = len(log)
            contexts[side].observe(new)
            baselines[side].observe(new)
            rich = battle.encode_rich(side)
            obs = contexts[side].encode(rich, side)
            assert obs.shape == (CONTEXT_OBS_SIZE,) and obs.dtype == np.float32
            np.testing.assert_array_equal(obs[:V5_OBS_SIZE], baselines[side].encode(rich, side))

            evidence = _orders(obs)[1, 0] if side == 0 else _orders(obs)[0, 1]
            if turn == 1:
                expected = [0, 0, 0]
            else:
                current = 1 if 3 <= turn <= 5 else without_wind
                expected = (
                    [current, int(turn >= 3), without_wind]
                    if side == 0
                    else [-current, 0, -current]
                )
            np.testing.assert_array_equal(evidence[:, 0], expected)
            assert not evidence[:, 1].any()
        if turn < 6:
            battle.submit(0, "move 2, move 1" if turn == 2 else "move 4, move 1")
            battle.submit(1, "move 2 2, move 4")


_SET_WIND = "|-sidestart|p1: p1|move: Tailwind"
_END_WIND = "|-sideend|p1: p1|move: Tailwind"
_SET_ROOM = "|-fieldstart|move: Trick Room"
_END_ROOM = "|-fieldend|move: Trick Room"
_P1 = "|move|p1a: Talonflame|Heat Wave|p2a: Gengar"
_P2 = "|move|p2a: Gengar|Shadow Ball|p1a: Talonflame"


def _pair_fixture():
    history = ContextOrder()
    history.observe(
        [
            "|switch|p1a: Talonflame|Talonflame|100/100",
            "|switch|p2a: Gengar|Gengar|100/100",
            "|turn|1",
        ]
    )
    rich = np.zeros(1208, dtype=np.float32)
    rich[3] = rich[6 * 95 + 3] = 1
    return history, rich


@pytest.mark.parametrize(
    "transition",
    [[_SET_WIND], [_SET_WIND, _END_WIND], [_SET_ROOM], [_SET_ROOM, _END_ROOM]],
)
def test_transitions_between_actions_do_not_create_evidence(transition):
    history, rich = _pair_fixture()
    history.observe([_P1, *transition, _P2, "|turn|2"])
    assert not _orders(history.encode(rich, 0)).any()


def test_opposite_room_channel_and_departure():
    history, rich = _pair_fixture()
    history.observe([_P1, _P2, "|turn|2", _SET_ROOM, _P2, _P1, "|turn|3"])
    order = _orders(history.encode(rich, 0))
    np.testing.assert_array_equal(order[0, 0], [[-1, 1], [0, 0], [-1, 1]])
    history.observe([_END_ROOM])
    np.testing.assert_array_equal(_orders(history.encode(rich, 0))[0, 0, 0], [1, -1])
    history.observe(
        [
            "|switch|p2a: Charizard|Charizard|100/100",
            "|switch|p2a: Gengar|Gengar|100/100",
        ]
    )
    assert not _orders(history.encode(rich, 0)).any()


def test_disabled_called_and_unequal_priority_actions_do_not_create_order():
    history, rich = _pair_fixture()
    history.observe(
        [
            "|cant|p1a: Talonflame|flinch",
            _P2,
            "|turn|2",
            _P1 + "|[from] move: Sleep Talk",
            _P2,
            "|turn|3",
            "|move|p1a: Talonflame|Protect|p1a: Talonflame",
            _P2,
        ]
    )
    assert not _orders(history.encode(rich, 0)).any()
