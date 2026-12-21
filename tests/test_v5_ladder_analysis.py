"""Information boundary and denominator checks for the ladder analysis."""

from offline.v5_ladder_analysis import move_coverage, public_turn_events


def test_move_coverage_uses_only_supplied_belief():
    prior = {
        "moves": {
            "known": ["protect"],
            "estimated": {"possibilities": [{"value": "heatwave", "probability": 0.8}]},
        },
        "coherent_set_configurations": {
            "possibilities": [
                {"moves": ["protect", "heatwave"], "probability": 0.7},
                {"moves": ["protect", "earthpower"], "probability": 0.3},
            ]
        },
    }
    assert move_coverage(prior, "protect")["already_known"]
    assert move_coverage(prior, "earthpower")["coherent_mass"] == 0.3
    assert not move_coverage(prior, "earthpower")["estimated_listed"]
    assert move_coverage(prior, "heatwave")["highest_estimated"]
    assert move_coverage(prior, "flashcannon")["coherent_mass"] == 0


def test_execution_window_excludes_private_requests_and_neighboring_turns():
    messages = [
        ["", "move", "p1a: Heatran", "Protect"],
        ["", "turn", "2"],
        ["", "request", '{"private": true}'],
        ["", "move", "p2a: Heatran", "Earth Power"],
        ["", "faint", "p1a: Heatran"],
        ["", "turn", "3"],
        ["", "move", "p2a: Heatran", "Protect"],
    ]
    counts, events = public_turn_events(messages, 2, "p1")
    assert counts == {"opponent/move": 1, "ours/faint": 1}
    assert [event[0] for event in events] == ["move", "faint"]


def test_called_move_metadata_is_restored_without_accepting_target_drift():
    import pytest
    from offline.v5_ladder_analysis import reconcile_calls, species_identity

    move = "|move|p1a: A|Round|p2b: B"
    called = move + "|[from] move: Round"
    assert reconcile_calls(move, called) == called
    with pytest.raises(ValueError):
        reconcile_calls(move.replace("p2b", "p2a"), called)
    assert species_identity("mimikyubusted") == species_identity("mimikyu")
    assert species_identity("mimikyu") != species_identity("raichu")
