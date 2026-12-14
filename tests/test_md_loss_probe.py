from vgc.rl.live_mirror import MirrorHypothesis

from offline.md_loss_probe import material, observed_ability, with_ability


def test_ability_oracle_does_not_modify_baseline_or_exchange_the_rest_of_the_set():
    hypothesis = MirrorHypothesis(
        weight=0.2,
        spreads={},
        sets={"indeedee": {"moves": ["followme"], "item": "sitrusberry"}},
        brought=("indeedee",),
    )
    variant = with_ability(hypothesis, "indeedeef", "psychicsurge")
    assert "ability" not in hypothesis.sets["indeedee"]
    assert variant.sets == {
        "indeedee": {"moves": ["followme"], "item": "sitrusberry", "ability": "psychicsurge"},
    }
    assert variant.weight == hypothesis.weight and variant.brought == hypothesis.brought


def test_ability_reveal_must_come_from_the_switching_slot_before_any_move():
    components = [{"kind": "switch", "id": "indeedeef"}, {"kind": "move", "id": "hypervoice"}]
    other_slot = "|-fieldstart|move: Electric Terrain|[from] ability: Electric Surge|[of] p2b: Nick"
    switch = "|switch|p2a: Nick|Indeedee-F, L50, F|100/100"
    right_slot = "|-fieldstart|move: Psychic Terrain|[from] ability: Psychic Surge|[of] p2a: Nick"
    move = "|move|p1a: Nick|Hyper Voice|p2a: Nick"
    assert observed_ability(
        [switch, other_slot, right_slot, move], "p2", components, "indeedeef"
    ) == ("psychicsurge")
    assert observed_ability(
        [switch, other_slot, move, right_slot], "p2", components, "indeedeef"
    ) is (None)


def test_trace_comparison_retains_consequences_but_ignores_move_name_with_no_effect():
    played = ["|move|p1a: Lou|Close Combat|p2a: Kim", "|-damage|p2a: Kim|5/100"]
    candidate = ["|move|p1a: Ray|Fake Out|p2a: Ami", "|-damage|p2a: Ami|5/100"]
    assert material(played) == material(candidate)
    assert material(played) != material([*candidate, "|faint|p2a: Ami"])
