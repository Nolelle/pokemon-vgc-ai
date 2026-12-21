from types import SimpleNamespace

from offline.v5_reply_study import ForkSpy, World, diversity_selection, select_sample
from offline.v5_reply_study_summary import summarize


def test_fork_spy_captures_distinct_columns_in_submission_order():
    root = SimpleNamespace(
        our_side_idx=0, opp_side_idx=1,
        battle=SimpleNamespace(turn=4, request_kind=lambda side: "move"),
    )
    world = World(root, 1.0)
    for opponent in ("move 1, move 2", "switch 3, move 2", "move 1, move 2"):
        clone = ForkSpy(world)
        clone.submit(0, "move 1, move 1")
        clone.submit(1, opponent)
    assert world.used
    assert list(world.selected) == ["move 1, move 2", "switch 3, move 2"]
    assert list(world.own) == ["move 1, move 1"]


def test_diversity_keeps_anchors_and_counts_switch_destinations():
    wires = ["top", "runner-up", "same-moves", "new-switch", "new-move"]
    signatures = {
        "top": (("move", "a", 1, False), ("move", "b", 1, False)),
        "runner-up": (("move", "a", 2, False), ("move", "b", 1, False)),
        "same-moves": (("move", "a", 1, False), ("move", "b", 2, False)),
        "new-switch": (("switch", "rillaboom"), ("move", "b", 1, False)),
        "new-move": (("move", "a", 1, False), ("move", "c", 1, False)),
    }
    assert diversity_selection(wires, signatures, width=4) == [
        "top", "runner-up", "new-switch", "new-move",
    ]


def test_summary_distinguishes_no_legal_world_fetch_and_final_pruning():
    def row(tag, labels, roster=True):
        return {
            "status": "ok", "battle_tag": tag,
            "components": [{"kind": "switch", "id": "x"}, {"kind": "unknown"}],
            "worlds": [
                {"used": True, "weight": weight, "slots": [label, None],
                 "switch_species_present": [roster, None]}
                for weight, label in labels
            ],
        }

    def hits(legal, fetched, selected):
        return {"legal": legal, "fetched": fetched, "selected": selected}

    rows = [
        row("covered", [(0.25, hits(1, 1, 1)), (0.75, hits(0, 0, 0))]),
        row("pruned", [(1.0, hits(1, 1, 0))]),
        row("fetch", [(1.0, hits(1, 0, 0))]),
        row("absent", [(1.0, hits(0, 0, 0))], roster=False),
    ]
    switches = summarize(rows)["switch"]
    assert switches["any_world_count"] == {"legal": 3, "fetched": 2, "selected": 1}
    assert switches["mean_world_mass"]["selected"] == 0.0625
    assert switches["miss_partition"] == {
        "covered": 1, "eight_column_pruning": 1, "twenty_four_pair_fetch": 1,
        "switch_destination_absent_from_roster": 1,
    }


def test_sample_is_reproducible_and_uses_one_turn_per_battle():
    rows = [
        {"status": "ok", "battle_tag": str(game), "decision_sequence": i,
         "components": [{"kind": kind}, {"kind": "move"}]}
        for game in range(10)
        for i, kind in enumerate(("switch", "move"))
    ]
    chosen = select_sample(rows, 6, 4)
    assert chosen == select_sample(rows, 6, 4)
    assert len(chosen) == 6
    assert list(chosen.values()).count(0) == list(chosen.values()).count(1) == 3
