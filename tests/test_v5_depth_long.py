"""Reject corrupted continuation schedules and scores before they enter the study."""

from copy import deepcopy

import pytest

from offline.arena_v51 import _summary
from offline.v5_depth_long_report import check_result
from selfplay.v5_depth_long import depth, validate


def test_long_schedule_rejects_reused_training_draw():
    seed = 21260000
    rows = [
        dict(
            seed=seed + depth.PARENT_BATCHES + i,
            games=depth.BATCH * (i + 1),
            opponent=depth.opponent(seed, i),
            steps=8,
        )
        for i in range(2500)
    ]
    validate(rows, seed)
    rows[1250]["seed"] = rows[1249]["seed"]
    with pytest.raises(ValueError):
        validate(rows, seed)


def test_long_eval_rejects_changed_seat_result():
    rows = [dict(pair=0, teams=[0, 1], winners=[0, 1]), dict(pair=1, teams=[1, 2], winners=[0, 0])]
    rosters = ["a", "b", "c"]
    result = dict(results=rows, seed=3, **_summary(rows, rosters))
    check_result(result, rosters, 3, 2)
    changed = deepcopy(result)
    changed["results"][0]["winners"][1] = 0
    with pytest.raises(ValueError):
        check_result(changed, rosters, 3, 2)
