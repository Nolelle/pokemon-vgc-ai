from __future__ import annotations

import numpy as np
import pytest

from vgc.rl.public_history import (
    ACTION_RANK,
    LAST_ATTEMPTED_MOVE,
    LAST_ELIGIBLE_MOVE,
    ORDER_START,
    OUTCOME_START,
    TARGET_START,
    PublicHistory,
    VisibleOutcome,
    encode_public_history,
)

pikapro = pytest.importorskip("pikapro")
witnesses = pytest.importorskip("offline.check_v5_history")

LEADS = [
    "|switch|p1a: Talonflame|Talonflame|100/100",
    "|switch|p1b: Sneasler|Sneasler|100/100",
    "|switch|p2a: Charizard|Charizard|100/100",
    "|switch|p2b: Gengar|Gengar|100/100",
    "|turn|1",
]


def _board() -> np.ndarray:
    obs = np.zeros(1208, dtype=np.float32)
    # Team ordering differs from the active positions on both sides.
    for row, position in [(1, 1), (4, 2), (10, 1), (7, 2)]:
        obs[row * 95 + 3] = position
    return obs


def _move_index(name: str) -> int:
    return pikapro.names("moves", "championsvgc").index(name) + 1


@pytest.mark.parametrize(
    "witness",
    [
        witnesses.check_encore,
        witnesses.check_previous_failure,
        witnesses.check_speed,
        witnesses.check_weather,
    ],
    ids=["encore", "previous-failure", "speed", "weather"],
)
def test_public_simulator_witness(witness) -> None:
    witness()


def test_spread_block_keeps_evidence_of_both_targets() -> None:
    outcome = [
        "|move|p2b: Gengar|Protect|p2b: Gengar",
        "|-singleturn|p2b: Gengar|Protect",
        "|move|p1a: Talonflame|Heat Wave|p2a: Charizard|[spread] p2a",
        "|-activate|p2b: Gengar|move: Protect",
        "|-damage|p2a: Charizard|93/100",
        "|upkeep",
        "|turn|2",
    ]
    obs = encode_public_history(_board(), [*LEADS, *outcome], side=0)
    actor = witnesses._active(obs, foe=False, slot=1)
    assert actor[OUTCOME_START + VisibleOutcome.PARTIAL] == 1
    assert actor[TARGET_START + 2 : TARGET_START + 4].tolist() == [1, 1]

    for evidence, expected in [
        ("|-miss|p1a: Talonflame|p2a: Charizard", VisibleOutcome.MISS),
        ("|-activate|p2a: Charizard|move: Wide Guard", VisibleOutcome.BLOCKED),
        ("|-fail|p1a: Talonflame", VisibleOutcome.FAIL),
    ]:
        logs = [
            *LEADS,
            "|move|p1a: Talonflame|Heat Wave|p2a: Charizard",
            evidence,
            "|-damage|p1a: Talonflame|90/100|[from] item: Life Orb",
            "|turn|2",
        ]
        row = witnesses._active(encode_public_history(_board(), logs, 0), foe=False, slot=1)
        assert row[OUTCOME_START + expected] == 1


def test_called_move_skip_swap_and_switch_keep_separate_histories() -> None:
    history = PublicHistory()
    history.observe(
        [
            *LEADS,
            "|move|p1a: Talonflame|Sleep Talk|p1a: Talonflame",
            "|move|p1a: Talonflame|Heat Wave|p2a: Charizard|[from] move: Sleep Talk",
            "|-damage|p2a: Charizard|90/100",
            "|turn|2",
        ]
    )
    row = witnesses._active(history.encode(_board(), 0), foe=False, slot=1)
    assert row[LAST_ELIGIBLE_MOVE] == _move_index("Sleep Talk")
    assert row[LAST_ATTEMPTED_MOVE] == _move_index("Heat Wave")
    assert row[ACTION_RANK] == 1 / 4

    history.observe(
        [
            "|cant|p1a: Talonflame|Disable|Heat Wave",
            "|replace|p1a: Talonflame|Talonflame",
            "|swap|p1a: Talonflame|1|[from] Ally Switch",
            "|turn|3",
        ]
    )
    obs = history.encode(_board(), 0)
    assert not witnesses._active(obs, foe=False, slot=1).any()
    row = witnesses._active(obs, foe=False, slot=2)
    assert row[LAST_ELIGIBLE_MOVE] == _move_index("Sleep Talk")
    assert row[LAST_ATTEMPTED_MOVE] == _move_index("Heat Wave")
    assert row[OUTCOME_START + VisibleOutcome.SKIPPED] == 1
    history.observe(["|drag|p1b: Garchomp|Garchomp|100/100"])
    assert not witnesses._active(history.encode(_board(), 0), foe=False, slot=2).any()


def test_turn_break_and_trick_room_gate_order_comparisons() -> None:
    history = PublicHistory()
    history.observe(
        [
            *LEADS,
            "|move|p1a: Talonflame|Heat Wave|p2a: Charizard",
            "|turn|2",
            "|move|p2a: Charizard|Heat Wave|p1a: Talonflame",
            "|-fieldstart|move: Trick Room",
            "|move|p1a: Talonflame|Heat Wave|p2a: Charizard",
            "|turn|3",
        ]
    )
    row = witnesses._active(history.encode(_board(), 0), foe=False, slot=1)
    assert not row[ORDER_START : ORDER_START + 4].any()
    history.observe(
        [
            "|move|p2a: Charizard|Heat Wave|p1a: Talonflame",
            "|move|p1a: Talonflame|Heat Wave|p2a: Charizard",
            "|turn|4",
        ]
    )
    row = witnesses._active(history.encode(_board(), 0), foe=False, slot=1)
    assert row[ORDER_START : ORDER_START + 4].tolist() == [0, 0, -1, 0]

    history.observe(["|switch|p2a: Talonflame|Talonflame|100/100"])
    row = witnesses._active(history.encode(_board(), 0), foe=False, slot=1)
    assert not row[ORDER_START : ORDER_START + 4].any()


def test_incremental_split_projection_and_weather_reset() -> None:
    prefix = [
        *LEADS,
        "|-weather|RainDance|[from] ability: Drizzle",
        "|-weather|RainDance|[upkeep]",
        "|move|p1a: Talonflame|Heat Wave|p2a: Charizard",
    ]
    suffix = ["|-damage|p2a: Charizard|99/100", "|turn|2"]
    expected = encode_public_history(_board(), [*prefix, *suffix], 0)
    assert expected[-1] == 1 / 8

    history = PublicHistory()
    history.observe([*prefix, "|split|p2"])
    history.observe(["|-damage|p2a: Charizard|157/159"])
    history.observe([*suffix, '|request|{"private":"not a public event"}'])
    np.testing.assert_array_equal(history.encode(_board(), 0), expected)

    history.observe(["|-weather|none"])
    assert history.encode(_board(), 0)[-1] == 0
    obs = _board()
    corrected = history.correct_search_weather(obs)
    np.testing.assert_array_equal(corrected, obs)
    assert not np.shares_memory(corrected, obs)
