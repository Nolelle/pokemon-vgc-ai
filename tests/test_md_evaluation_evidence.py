"""Integrity checks for paired scoring and retrospective move labels."""

import pytest

from offline.evaluate_md_waves import summarize
from offline.md_ladder_baseline import observed_moves


def test_swapped_leg_and_unfinished_pairs():
    base = dict(opponent=0, archetype="sun", partner_style="sand", candidate=[], baseline=[])
    records = [
        dict(base, id=0, leg=0, score=1),
        dict(base, id=0, leg=1, score=0.5),
        dict(base, id=1, leg=0, score=0),
        dict(base, id=1, leg=1, error="failed"),
    ]
    general = summarize(records, "general")
    assert general["groups"]["overall"]["candidate_score"] == 0.75
    assert general["general_by_opposing_style"]["sand"]["candidate_score"] == 0.5
    assert general["error_attempts"] == general["partial"] == 1
    assert summarize(records, "ladder")["groups"]["overall"]["difference"] == 0.5
    with pytest.raises(ValueError, match="Duplicate"):
        summarize(records + records[:1], "general")


def test_only_original_slot_and_predecision_belief_are_scored():
    opponent = dict(
        species={"value": "example"},
        moves={"known": [], "estimated": {}},
        coherent_set_configurations={"possibilities": [{"moves": ["first"]}]},
    )
    decision = dict(
        phase="move",
        observation_cutoff=1,
        belief={"opponent": [opponent]},
        state={"opponent_side": {"active_species": ["example", "example"]}},
    )
    bundle = dict(
        player_side="p1",
        decisions=[decision],
        messages=[
            ["", "move", "p2a: Name", "Before"],
            ["", "move", "p2a: Name", "First"],
            ["", "switch", "p2b: Replacement"],
            ["", "move", "p2b: Replacement", "Called"],
            ["", "turn", "3"],
            ["", "move", "p2a: Name", "Later"],
        ],
    )
    assert list(observed_moves(bundle)) == [("in_saved_set", "first"), ("excluded", "called")]
