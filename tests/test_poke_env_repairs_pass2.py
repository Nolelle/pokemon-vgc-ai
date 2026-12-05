"""Regression tests for the second battle-parsing audit pass (slots, reveals, disguises, Megas).

Line shapes are copied from audit traces; helpers come from `test_poke_env_repairs`.
"""

from __future__ import annotations

import pytest
from poke_env.battle import Field
from test_poke_env_repairs import LEADS, foe, play, without

from vgc.mechanics_state import snapshot_battle
from vgc.poke_env_compat import normalize_for_poke_env

BASE = LEADS[:1] + ["|switch|p2a: Alcremie|Alcremie, L50, F|100/100"]


def test_block_line_reveals_the_holders_ability() -> None:
    lines = BASE + ["|-block|p2a: Alcremie|ability: Aroma Veil|[of] p2a: Alcremie"]
    assert foe(play(lines), "Alcremie").ability == "aromaveil"
    with without("ability_reveal_of_holder"):
        assert foe(play(lines), "Alcremie").ability != "aromaveil"


def test_trace_line_reveals_the_traced_foes_ability() -> None:
    lines = LEADS[:1] + [
        "|switch|p2a: Gardevoir|Gardevoir, L50, F|100/100",
        "|switch|p2b: Alcremie|Alcremie, L50, F|100/100",
        "|-ability|p1a: Heracross|Adaptability|Trace|[from] ability: Trace|[of] p2b: Alcremie",
    ]
    assert foe(play(lines), "Alcremie").ability == "adaptability"


@pytest.mark.parametrize(
    ("line", "item"),
    [
        ("|-activate|p2a: Alcremie|item: Quick Claw", "quickclaw"),
        ("|-heal|p2a: Alcremie|50/100|[from] item: Shell Bell|[of] p1a: Heracross", "shellbell"),
        ("|-mega|p2a: Alcremie|Alcremie|Alcremite", "alcremite"),
    ],
)
def test_effect_lines_reveal_a_foes_held_item(line: str, item: str) -> None:
    assert foe(play(BASE + [line]), "Alcremie").item == item
    with without("item_effect_reveal", "mega_stone_known"):
        assert foe(play(BASE + [line]), "Alcremie").item != item


def test_trick_shows_the_received_item_and_a_consumed_white_herb_stays_gone() -> None:
    shown = play(
        BASE
        + [
            "|move|p2a: Alcremie|Trick|p1a: Heracross",
            "|-activate|p2a: Alcremie|move: Trick|[of] p1a: Heracross",
            "|-item|p2a: Alcremie|Sitrus Berry|[from] move: Trick",
        ]
    )
    assert foe(shown, "Alcremie").item == "sitrusberry"
    herb = play(
        BASE
        + [
            "|move|p2a: Alcremie|Trick|p1a: Heracross",
            "|-activate|p2a: Alcremie|move: Trick|[of] p1a: Heracross",
            "|-enditem|p2a: Alcremie|White Herb",
            "|-item|p2a: Alcremie|White Herb|[from] move: Trick",
        ]
    )
    assert foe(herb, "Alcremie").item is None


def test_trick_or_treat_adds_a_third_type() -> None:
    lines = BASE + ["|-start|p2a: Alcremie|typeadd|Ghost|[from] move: Trick-or-Treat"]
    assert {t.name for t in foe(play(lines), "Alcremie").types} == {"FAIRY", "GHOST"}
    with without("typeadd_third_type"):
        assert {t.name for t in foe(play(lines), "Alcremie").types} == {"FAIRY"}


def test_illusion_break_gives_the_disguise_back_its_own_state() -> None:
    lines = LEADS[:1] + [
        "|switch|p2a: Torkoal|Torkoal, L50, F|100/100",
        "|switch|p2b: Zoroark|Zoroark, L50, F|100/100",
        "|switch|p2b: Alcremie|Alcremie, L50, F|100/100",  # a Zoroark disguised as Alcremie
        "|move|p2b: Alcremie|Nasty Plot|p2b: Alcremie",
        "|-damage|p2b: Alcremie|40/100",
        "|replace|p2b: Zoroark|Zoroark, L50, F",
        "|-end|p2b: Zoroark|Illusion",
    ]
    battle = play(lines)
    assert "nastyplot" not in foe(battle, "Alcremie").moves
    assert "nastyplot" in foe(battle, "Zoroark").moves
    assert foe(battle, "Zoroark").current_hp_fraction == pytest.approx(0.4)
    with without("illusion_restore_disguise"):
        assert "nastyplot" in foe(play(lines), "Alcremie").moves


def test_illusion_break_keeps_the_real_disguise_pokemon_active_in_the_other_slot() -> None:
    """Fuzz regression: Zoroark kept Vivillon's name in p2b while the real Vivillon switched
    into p2a. The two share one poke-env entry, so the break benched it: the foe had NO
    active Pokemon for the rest of the game and the Rust search returned no legal order."""

    lines = LEADS[:1] + [
        "|switch|p2a: Torkoal|Torkoal, L50, F|100/100",
        "|switch|p2b: Zoroark|Zoroark, L50, F|100/100",
        "|switch|p2b: Vivillon|Vivillon, L50, F|46/100",  # a Zoroark disguised as Vivillon
        "|faint|p2a: Torkoal",
        "|switch|p2a: Vivillon|Vivillon, L50, F|100/100",  # the real Vivillon
        "|turn|5",
        "|-damage|p2b: Vivillon|16/100",
        "|replace|p2b: Zoroark|Zoroark, L50, F",
        "|-end|p2b: Zoroark|Illusion",
    ]
    battle = play(lines)
    actives = [m.species if m else None for m in battle.opponent_active_pokemon]
    assert actives == ["vivillon", "zoroark"]
    assert foe(battle, "Vivillon").current_hp_fraction == pytest.approx(1.0)
    assert foe(battle, "Zoroark").current_hp_fraction == pytest.approx(0.16)
    with without("illusion_collision_active"):
        assert play(lines).opponent_active_pokemon[0] is None


def test_protect_called_by_copycat_starts_the_protect_chain() -> None:
    """Mirror-audit regression: Copycat -> Wide Guard adds Showdown's `stall` volatile, but
    poke-env does not reveal a called move and zeroed the chain, so the search thought a
    second Wide Guard next turn was certain to work."""

    lines = LEADS + [
        "|move|p2a: Alcremie|Copycat|p2a: Alcremie",
        "|move|p2a: Alcremie|Wide Guard|p2a: Alcremie|[from] move: Copycat",
        "|-singleturn|p2a: Alcremie|Wide Guard",
        "|upkeep",
        "|turn|2",
    ]
    assert foe(play(lines), "Alcremie").protect_counter == 1
    with without("called_protect_chain"):
        assert foe(play(lines), "Alcremie").protect_counter == 0


def test_yawn_survives_a_sleep_from_another_move_until_its_end_line() -> None:
    """Mirror-audit regression: Yawn, then Sleep Powder. Showdown keeps the Yawn volatile until
    it expires with `-end ... [silent]`; poke-env dropped it as soon as the target slept."""

    from poke_env.battle import Effect

    lines = LEADS + [
        "|move|p1b: Vivillon|Yawn|p2a: Alcremie",
        "|-start|p2a: Alcremie|move: Yawn|[of] p1b: Vivillon",
        "|move|p1a: Heracross|Spore|p2a: Alcremie",
        "|-status|p2a: Alcremie|slp|[from] move: Spore",
        "|-damage|p2a: Alcremie|90/100 slp",
        "|upkeep",
        "|turn|2",
    ]
    assert Effect.YAWN in foe(play(lines), "Alcremie").effects
    ended = lines + ["|-end|p2a: Alcremie|move: Yawn|[silent]"]
    assert Effect.YAWN not in foe(play(ended), "Alcremie").effects
    with without("yawn_survives_sleep"):
        assert Effect.YAWN not in foe(play(lines), "Alcremie").effects


def test_meganium_is_not_mistaken_for_a_mega_forme() -> None:
    def snap(extra: list[str]):
        battle = play(LEADS[:1] + ["|switch|p2a: Meganium|Meganium, L50, M|100/100", *extra])
        return next(
            m for m in snapshot_battle(battle).opponent_side.pokemon if m.name == "Meganium"
        )

    plain = snap([])
    assert plain.species_id == "meganium" and not plain.mega_evolved
    mega = snap(
        [
            "|detailschange|p2a: Meganium|Meganium-Mega, L50, M",
            "|-mega|p2a: Meganium|Meganium|Meganiumite",
        ]
    )
    assert mega.species_id == "meganiummega" and mega.mega_evolved


def test_fairy_lock_is_recorded_and_ends() -> None:
    battle = play(LEADS + ["|-fieldactivate|move: Fairy Lock", "|upkeep", "|turn|2"])
    assert Field.FAIRY_LOCK in battle.fields
    for turn in (3, 4):
        for line in ("|upkeep", f"|turn|{turn}"):
            battle.parse_message(normalize_for_poke_env(line.split("|")))
    assert Field.FAIRY_LOCK not in battle.fields


def test_magic_bounce_reflection_keeps_a_pending_recharge() -> None:
    """Fuzz regression: Mega Absol used Giga Impact, then bounced Sweet Kiss with Magic Bounce.
    poke-env treats the bounced move as Absol moving and cleared its recharge, so the search
    rebuilt Absol free to act (Struggle) while Showdown only offered Recharge."""

    lines = LEADS + [
        "|switch|p2b: Absol|Absol-Mega, L50, M|100/100",
        "|move|p2b: Absol|Giga Impact|p1a: Heracross",
        "|-damage|p1a: Heracross|20/100",
        "|-mustrecharge|p2b: Absol",
        "|move|p1b: Vivillon|Sweet Kiss|p2b: Absol",
        "|move|p2b: Absol|Sweet Kiss|p1b: Vivillon|[from] ability: Magic Bounce",
        "|upkeep",
        "|turn|2",
    ]
    assert foe(play(lines), "Absol").must_recharge
    with without("reflected_move_keeps_recharge"):
        assert not foe(play(lines), "Absol").must_recharge


def test_disable_on_a_foe_that_mega_evolved_from_another_forme_reaches_the_mirror() -> None:
    """Mirror-audit regression: Floette-Eternal Mega Evolved, then Cursed Body disabled its
    move. The Disable record is keyed by the forme it switched in as, so the mirror's lookup
    by the current forme missed it and the rebuilt Floette could still use the move."""

    from vgc.battle_memory import BattleMemory
    from vgc.rl.live_mirror import _disabled_move_payload

    lines = LEADS + [
        "|switch|p2a: Floette|Floette-Eternal, L50, F|100/100",
        "|detailschange|p2a: Floette|Floette-Mega, L50, F",
        "|-mega|p2a: Floette|Floette|Floettite",
        "|-start|p2a: Floette|Disable|Petal Blizzard|[from] ability: Cursed Body|[of] p1a: Heracross",
        "|upkeep",
        "|turn|2",
    ]
    battle = play(lines)
    memory = BattleMemory("t")
    memory.our_role = "p1"
    memory.observe_protocol([line.split("|") for line in lines])
    battle._vgc_battle_memory = memory
    payload = _disabled_move_payload(battle)
    assert {"disabledMove": "petalblizzard"} in payload["opponent"].values()
