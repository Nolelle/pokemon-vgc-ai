import pytest

from offline.md_loss_analysis import (
    comparable_groups,
    matched_metric,
    modeled_evidence,
    turn_events,
)


def test_public_events_stop_before_next_turn_and_follow_player_side():
    messages = [
        ["", "faint", "p2a: Earlier"],
        ["", "move", "p1a: Opponent", "Blizzard", "p2a: Lead"],
        ["", "-miss", "p1a: Opponent", "p2a: Lead"],
        ["", "-crit", "p2b: Partner"],
        ["", "faint", "p2b: Partner"],
        ["", "turn", "2"],
        ["", "faint", "p1a: Opponent"],
    ]
    counts, evidence = turn_events(messages, 1, own_side="p2")
    assert counts == {"opponent/-miss": 1, "ours/-crit": 1, "ours/faint": 1}
    assert [m[0] for m in evidence] == ["move", "-miss", "-crit", "faint"]


def test_a_costly_omission_in_one_world_can_coexist_with_a_covered_reply():
    played = {"value_range": [-0.4, 0.1], "alternative_regret_range": [0.0, 0.4]}
    search = {"value_range": [0.2, 0.3]}
    row = {
        "played_wire": "/choose move blizzard, pass",
        "search": {"top_wire": "/choose move protect, pass"},
        "coverage": [
            {"used_in_search": True, "joint": {"legal_variants": 2, "searched_variants": 2}},
            {"used_in_search": True, "joint": {"legal_variants": 2, "searched_variants": 0}},
        ],
        "counterfactuals": [
            {
                "world": 0,
                "weight": 0.75,
                "scores": {"played": played | {"omission_loss_range": None}, "search": search},
            },
            {
                "world": 1,
                "weight": 0.25,
                "scores": {
                    "played": played | {"omission_loss_range": [0.25, 0.35]},
                    "search": search,
                },
            },
        ],
    }
    result = modeled_evidence(row)
    assert result["joint_reply"] == "covered"
    assert result["costly_omission_worlds"] == 1
    assert result["costly_omission_weight"] == 0.25
    assert result["played_regret_bound"] == pytest.approx([0.0, 0.4])
    assert result["search_vs_played_bound"] == pytest.approx([0.1, 0.7])


def test_matched_estimate_keeps_unknowns_out_of_denominators_and_weights_players_equally():
    def game(opponent, roster, won, flag, lead=("lead1", "lead2")):
        return {
            "opponent": opponent,
            "preview_roster": [roster],
            "won": won,
            "opening": {"signal": flag},
            "turns": [{"active": {"opponent": lead}}],
        }

    games = [
        game("A", "roster1", False, True),
        game("a", "roster1", True, False),
        game("a", "roster1", True, None),
        game("a", "roster2", False, True),  # Same player, different roster without a control.
        game("B", "roster1", False, False),
        game("B", "roster1", True, True, lead=("lead3", "lead4")),
        game("B", "roster1", True, True, lead=("lead3", "lead4")),
    ]
    groups = comparable_groups(games)
    assert len(groups) == 2
    result = matched_metric(groups, "signal")
    assert result["counts"]["win"] == {"flagged": 2, "eligible": 3}
    assert result["equal_opponent_loss_minus_win"] == 0.0
    assert result["leave_one_opponent_out_range"] == [-1.0, 1.0]
    assert len(comparable_groups(games, same_lead=True)) == 1
