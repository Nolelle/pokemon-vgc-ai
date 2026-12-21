"""Guard the live intervention assignment and public reply coverage unit."""

import pytest
from ladder.v5_coverage_blocks import campaign, runner, validate
from offline.v5_coverage_screen import count


def test_balanced_and_resume():
    with campaign("reply24"):
        assert len(runner.SCHEDULE) == 40
        assert runner.SCHEDULE[::2].count("reply24") == 10
        for i in range(0, 200, 10):
            assert {runner.arm_at(i), runner.arm_at(i + 5)} == {"reply8", "reply24"}
            assert runner.next_block(i + 7) == (runner.arm_at(i + 5), 3)
        assert runner.next_block(200) is None


def test_never_join_actions_from_different_worlds_or_columns():
    move = ("move", "protect", 0, False)
    swap = ("switch", "salamence")
    labels = [dict(kind="move", id="protect", mega=False), dict(kind="switch", id="salamence")]
    a, b = [move, move], [swap, swap]
    for worlds in ([[a], [b]], [[a, b]]):
        c = count(labels, worlds, 1)
        assert c["move_hit"] == c["switch_hit"] == 1 and c["joint_hit"] == 0
    assert count(labels, [[[move, swap]]], 1)["joint_hit"] == 1
    assert not count([labels[0], {"kind": "unknown"}], [[a]], 1)["joint"]


def test_wrong_width_or_shadow_fails():
    audit = dict(
        opponent_width_requested=8,
        opponent_width_effective=8,
        opponent_diversity=False,
        opponent_columns=[1],
        opponent_replies=[dict(selected=["one"], baseline=["one"])],
    )
    note = dict(reply_audit=audit, budget_trimmed=False)
    validate(note, "reply8")
    with pytest.raises(ValueError):
        validate(note, "reply24")
    audit["opponent_replies"][0]["baseline"] = ["two"]
    with pytest.raises(ValueError):
        validate(note, "reply8")
