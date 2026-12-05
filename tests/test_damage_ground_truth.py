"""Ground-truth verification of `vgc.damage.damage_range` against the real sim.

Each case drives a minimal `[Gen 9 Champions] (Doubles) Custom Game` battle via
`tools/sim_probe.mjs`, reads the actual damage dealt from the `|-damage|` protocol line,
and asserts it falls within `damage_range`'s `[min_damage, max_damage]` -- the random roll
means we can't assert an exact number, containment IS the point (see module docstring in
`src/vgc/damage.py` and the Phase 2a task spec).

Uses a small set of canonical species throughout (Garchomp, Klefki, Torkoal, Scizor,
Feraligatr, Dragonite, Azumarill) and leans hard on the fact that `Custom Game` doesn't
validate move/item/ability legality (see `tests/sim_harness.py`'s docstring) to force
whatever ability/item/move isolates one mechanic at a time onto a convenient body, mixing
species/abilities that would never legally co-occur on the ladder. That's intentional and
matches how a damage calculator is normally exercised ("what if this had Tinted Lens") --
it is NOT a claim that these combinations are legal teams.
"""

from __future__ import annotations

import pytest

from vgc.damage import DamageResult, FieldState, PokemonState, damage_range

from sim_harness import first_damage_delta, pokeset, run_scenario

pytestmark = pytest.mark.integration

SINGLES = "gen9championscustomgame"
DOUBLES = "gen9championsdoublescustomgame"


def assert_actual_in_range(result: DamageResult, actual: int) -> None:
    assert result.min_damage <= actual <= result.max_damage, (
        f"actual damage {actual} not in [{result.min_damage}, {result.max_damage}]; "
        f"breakdown={result.breakdown}"
    )


def _run_single_hit(
    attacker_set: dict,
    defender_set: dict,
    move: str,
    setup_evals: tuple[str, ...] = (),
    seed: tuple[int, int, int, int] = (1, 2, 3, 4),
) -> tuple[list[str], int]:
    """Minimal singles battle: team preview, optional `>eval` setup, attacker uses
    `move`, defender uses a harmless `splash`. Returns (log, actual damage on p2a).
    """
    commands = [
        "p1 team 1",
        "p2 team 1",
        *setup_evals,
        f"p1 move {move}",
        "p2 move splash",
    ]
    result = run_scenario(SINGLES, [attacker_set], [defender_set], commands, seed=seed)
    actual = first_damage_delta(result["log"], "p2a")
    return result["log"], actual


def _run_single_hit_expect_immune(
    attacker_set: dict,
    defender_set: dict,
    move: str,
    setup_evals: tuple[str, ...] = (),
    seed: tuple[int, int, int, int] = (1, 2, 3, 4),
) -> list[str]:
    """Like `_run_single_hit`, but for cases expected to be a total immunity -- no
    `|-damage|` line is emitted at all, so this just returns the log for the caller to
    assert `-immune` appears in (rather than trying to compute a damage delta of 0 from
    a `-damage` line that will never exist).
    """
    commands = [
        "p1 team 1",
        "p2 team 1",
        *setup_evals,
        f"p1 move {move}",
        "p2 move splash",
    ]
    result = run_scenario(SINGLES, [attacker_set], [defender_set], commands, seed=seed)
    return result["log"]


# --- physical / special, STAB / not, effectiveness ---------------------------------------


def test_physical_stab_super_effective() -> None:
    # Ground (STAB) vs Steel/Fairy: Steel is 2x weak to Ground, Fairy neutral -> 2x.
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "earthquake")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["type_effectiveness"] == 2.0
    assert result.breakdown["stab"] == 1.5
    assert_actual_in_range(result, actual)


def test_physical_not_stab_resisted() -> None:
    # Normal (not STAB for Garchomp) vs Steel/Fairy: Steel resists Normal 0.5x -> 0.5x.
    attacker_set = pokeset(
        "Garchomp", ["bodyslam"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "bodyslam")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "bodyslam", FieldState(is_doubles=False))
    assert result.breakdown["type_effectiveness"] == 0.5
    assert result.breakdown["stab"] == 1.0
    assert_actual_in_range(result, actual)


def test_special_stab_double_super_effective() -> None:
    # Fire (STAB) vs Bug/Steel: both 2x weak to Fire -> 4x. White Smoke (not Drought) so
    # no incidental weather. Ember (40bp), not Flamethrower -- a 4x-effective STAB
    # Flamethrower one-shots even a maximally SpD-invested Scizor (its 177 max HP is
    # fixed, same Stat Points ceiling issue as test_life_orb_boosts_damage), which would
    # turn the `|-damage|` line into an uninformative `0 fnt`.
    attacker_set = pokeset(
        "Torkoal", ["ember"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="White Smoke"
    )
    defender_set = pokeset("Scizor", ["splash"], nature="Calm", sp={"hp": 32, "spd": 32, "def": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "ember")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("scizor", sp_spread={"hp": 32, "spd": 32, "def": 2}, nature="calm")
    result = damage_range(attacker, defender, "ember", FieldState(is_doubles=False))
    assert result.breakdown["type_effectiveness"] == 4.0
    assert_actual_in_range(result, actual)


def test_special_resisted() -> None:
    # Fire vs pure Water: resisted 0.5x.
    attacker_set = pokeset(
        "Torkoal", ["flamethrower"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="White Smoke"
    )
    defender_set = pokeset("Feraligatr", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "flamethrower")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("feraligatr", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "flamethrower", FieldState(is_doubles=False))
    assert result.breakdown["type_effectiveness"] == 0.5
    assert_actual_in_range(result, actual)


# --- doubles spread move + weather + Life Orb (all at once, deliberately) ----------------


def test_doubles_spread_move_with_sun_and_life_orb() -> None:
    p1_team = [
        pokeset(
            "Torkoal", ["heatwave"], nature="Quiet", sp={"hp": 32, "spa": 32, "spd": 2},
            ability="Drought", item="Life Orb",
        ),
        pokeset("Whimsicott", ["protect"], nature="Timid", sp={"hp": 32, "spe": 32}, ability="Prankster"),
    ]
    p2_team = [
        pokeset("Clefable", ["followme"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Magic Guard"),
        pokeset("Grimmsnarl", ["bulkup"], nature="Relaxed", sp={"hp": 32, "atk": 32, "def": 2}, ability="Prankster"),
    ]
    commands = [
        "p1 team 12",
        "p2 team 12",
        "p1 move heatwave, move protect",
        "p2 move followme, move bulkup",
    ]
    result = run_scenario(DOUBLES, p1_team, p2_team, commands, seed=(5, 6, 7, 8))
    # Grimmsnarl (p2b) gets +1 Def from Bulk Up (Prankster priority) before Heat Wave
    # connects -- Clefable (p2a) is missed by Heat Wave under this seed (confirmed by
    # replaying tools/sim_probe.mjs during development), so only p2b is asserted here.
    actual = first_damage_delta(result["log"], "p2b")

    attacker = PokemonState(
        "torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="quiet", ability="drought", item="lifeorb"
    )
    defender = PokemonState(
        "grimmsnarl", sp_spread={"hp": 32, "atk": 32, "def": 2}, nature="relaxed", boosts={"def": 1}
    )
    field = FieldState(weather="sun", is_doubles=True, num_targets=2)
    result_calc = damage_range(attacker, defender, "heatwave", field)
    assert result_calc.breakdown["spread_modifier"] == 0.75
    assert result_calc.breakdown["weather_modifier"] == 1.5
    assert_actual_in_range(result_calc, actual)


# --- weather -------------------------------------------------------------------------------


def test_weather_rain_boosts_water_move() -> None:
    # "Drizzle" forced onto Garchomp (not its real ability -- Custom Game doesn't
    # validate; see module docstring) purely to auto-set rain at switch-in.
    attacker_set = pokeset(
        "Garchomp", ["waterfall"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Drizzle"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "waterfall")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "waterfall", FieldState(weather="rain", is_doubles=False))
    assert result.breakdown["weather_modifier"] == 1.5
    assert result.breakdown["type_effectiveness"] == 1.0  # Water vs Steel/Fairy is neutral
    assert_actual_in_range(result, actual)


def test_weather_rain_cuts_fire_move() -> None:
    attacker_set = pokeset(
        "Torkoal", ["flamethrower"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="Drizzle"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "flamethrower")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "flamethrower", FieldState(weather="rain", is_doubles=False))
    assert result.breakdown["weather_modifier"] == 0.5
    assert_actual_in_range(result, actual)


def test_sandstorm_boosts_rock_type_special_defense() -> None:
    # Tyranitar's own Sand Stream summons sand on switch-in; the control swaps it for
    # Unnerve (hidden ability) so no weather is up. Sand gives Rock types 1.5x Sp. Def.
    attacker_set = pokeset(
        "Garchomp", ["dragonpulse"], nature="Modest", sp={"hp": 30, "spa": 32, "spe": 4}, ability="Rough Skin"
    )
    sand_set = pokeset("Tyranitar", ["splash"], nature="Careful", sp={"hp": 32, "spd": 32}, ability="Sand Stream")
    clear_set = pokeset("Tyranitar", ["splash"], nature="Careful", sp={"hp": 32, "spd": 32}, ability="Unnerve")
    _, actual_sand = _run_single_hit(attacker_set, sand_set, "dragonpulse")
    _, actual_clear = _run_single_hit(attacker_set, clear_set, "dragonpulse")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "spa": 32, "spe": 4}, nature="modest")
    defender = PokemonState("tyranitar", sp_spread={"hp": 32, "spd": 32}, nature="careful")
    sand = damage_range(attacker, defender, "dragonpulse", FieldState(weather="sand", is_doubles=False))
    clear = damage_range(attacker, defender, "dragonpulse", FieldState(is_doubles=False))
    assert sand.breakdown["defense_stat"] == "spd"
    assert sand.breakdown["defense_value"] == clear.breakdown["defense_value"] * 3 // 2
    assert_actual_in_range(sand, actual_sand)
    assert_actual_in_range(clear, actual_clear)
    assert actual_sand < actual_clear


def test_sandstorm_does_not_boost_physical_defense_or_non_rock_types() -> None:
    attacker = PokemonState("garchomp", sp_spread={"atk": 32}, nature="adamant")
    rock = PokemonState("tyranitar", sp_spread={"def": 32}, nature="impish")
    other = PokemonState("klefki", sp_spread={"spd": 32}, nature="calm")
    sand = FieldState(weather="sand", is_doubles=False)
    clear = FieldState(is_doubles=False)
    assert (
        damage_range(attacker, rock, "earthquake", sand).breakdown["defense_value"]
        == damage_range(attacker, rock, "earthquake", clear).breakdown["defense_value"]
    )
    special = PokemonState("garchomp", sp_spread={"spa": 32}, nature="modest")
    assert (
        damage_range(special, other, "dragonpulse", sand).breakdown["defense_value"]
        == damage_range(special, other, "dragonpulse", clear).breakdown["defense_value"]
    )


def test_snow_boosts_ice_type_defense() -> None:
    # Garchomp with Snow Warning (forced; Custom Game does not validate) summons snow on
    # switch-in. Snow gives Ice types 1.5x Def. The control keeps Garchomp's Rough Skin.
    snow_attacker = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 32, "spe": 4}, ability="Snow Warning"
    )
    clear_attacker = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 32, "spe": 4}, ability="Rough Skin"
    )
    defender_set = pokeset("Glaceon", ["splash"], nature="Bold", sp={"hp": 32, "def": 32}, ability="Ice Body")
    _, actual_snow = _run_single_hit(snow_attacker, defender_set, "earthquake")
    _, actual_clear = _run_single_hit(clear_attacker, defender_set, "earthquake")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 32, "spe": 4}, nature="adamant")
    defender = PokemonState("glaceon", sp_spread={"hp": 32, "def": 32}, nature="bold")
    snow = damage_range(attacker, defender, "earthquake", FieldState(weather="snow", is_doubles=False))
    clear = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert snow.breakdown["defense_stat"] == "def"
    assert snow.breakdown["defense_value"] == clear.breakdown["defense_value"] * 3 // 2
    assert_actual_in_range(snow, actual_snow)
    assert_actual_in_range(clear, actual_clear)
    assert actual_snow < actual_clear


def test_sandstorm_rounding_matches_engine_for_odd_stat() -> None:
    # An odd Sp. Def lands on an exact half; the engine's modify() rounds it DOWN.
    attacker_set = pokeset(
        "Garchomp", ["dragonpulse"], nature="Modest", sp={"hp": 30, "spa": 32, "spe": 4}, ability="Rough Skin"
    )
    sand_set = pokeset("Tyranitar", ["splash"], nature="Hardy", sp={"hp": 32, "spd": 31}, ability="Sand Stream")
    _, actual = _run_single_hit(attacker_set, sand_set, "dragonpulse")
    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "spa": 32, "spe": 4}, nature="modest")
    defender = PokemonState("tyranitar", sp_spread={"hp": 32, "spd": 31}, nature="hardy")
    clear = damage_range(attacker, defender, "dragonpulse", FieldState(is_doubles=False))
    sand = damage_range(attacker, defender, "dragonpulse", FieldState(weather="sand", is_doubles=False))
    raw = clear.breakdown["defense_value"]
    assert raw % 2 == 1
    assert sand.breakdown["defense_value"] == raw * 3 // 2  # floor of x.5
    assert_actual_in_range(sand, actual)


# --- stat-override moves (Body Press / Foul Play / Psyshock) ------------------------------


def test_body_press_uses_user_defense_and_defense_stage() -> None:
    attacker_set = pokeset(
        "Archaludon", ["bodypress"], nature="Bold", sp={"hp": 30, "def": 32, "spe": 4}, ability="Sturdy"
    )
    defender_set = pokeset("Garchomp", ["splash"], nature="Impish", sp={"hp": 32, "def": 32}, ability="Rough Skin")
    attacker = PokemonState("archaludon", sp_spread={"hp": 30, "def": 32, "spe": 4}, nature="bold")
    boosted = PokemonState(
        "archaludon", sp_spread={"hp": 30, "def": 32, "spe": 4}, nature="bold", boosts={"def": 2}
    )
    defender = PokemonState("garchomp", sp_spread={"hp": 32, "def": 32}, nature="impish")
    field = FieldState(is_doubles=False)

    _, plain_actual = _run_single_hit(attacker_set, defender_set, "bodypress")
    _, boosted_actual = _run_single_hit(
        attacker_set, defender_set, "bodypress", setup_evals=("eval p1active.setBoost({def: 2})",)
    )
    plain = damage_range(attacker, defender, "bodypress", field)
    boosted_calc = damage_range(boosted, defender, "bodypress", field)
    assert plain.breakdown["attack_stat"] == "def"
    assert_actual_in_range(plain, plain_actual)
    assert_actual_in_range(boosted_calc, boosted_actual)
    assert boosted_actual > plain_actual


def test_foul_play_uses_target_attack_and_target_attack_stage() -> None:
    attacker_set = pokeset("Umbreon", ["foulplay"], nature="Calm", sp={"hp": 32, "spd": 32}, ability="Synchronize")
    defender_set = pokeset("Garchomp", ["splash"], nature="Adamant", sp={"hp": 32, "atk": 32, "def": 2})
    attacker = PokemonState("umbreon", sp_spread={"hp": 32, "spd": 32}, nature="calm")
    defender = PokemonState("garchomp", sp_spread={"hp": 32, "atk": 32, "def": 2}, nature="adamant")
    boosted_defender = PokemonState(
        "garchomp", sp_spread={"hp": 32, "atk": 32, "def": 2}, nature="adamant", boosts={"atk": 2}
    )
    field = FieldState(is_doubles=False)

    _, plain_actual = _run_single_hit(attacker_set, defender_set, "foulplay")
    _, boosted_actual = _run_single_hit(
        attacker_set, defender_set, "foulplay", setup_evals=("eval p2active.setBoost({atk: 2})",)
    )
    plain = damage_range(attacker, defender, "foulplay", field)
    boosted = damage_range(attacker, boosted_defender, "foulplay", field)
    assert_actual_in_range(plain, plain_actual)
    assert_actual_in_range(boosted, boosted_actual)
    assert boosted_actual > plain_actual


def test_psyshock_hits_defense_not_special_defense() -> None:
    attacker_set = pokeset("Gardevoir", ["psyshock", "psychic"], nature="Modest", sp={"hp": 32, "spa": 32}, ability="Trace")
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 2, "spd": 32})
    attacker = PokemonState("gardevoir", sp_spread={"hp": 32, "spa": 32}, nature="modest")
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 2, "spd": 32}, nature="bold")
    field = FieldState(is_doubles=False)

    _, shock_actual = _run_single_hit(attacker_set, defender_set, "psyshock")
    _, psychic_actual = _run_single_hit(attacker_set, defender_set, "psychic")
    shock = damage_range(attacker, defender, "psyshock", field)
    psychic = damage_range(attacker, defender, "psychic", field)
    assert shock.breakdown["defense_stat"] == "def"
    assert_actual_in_range(shock, shock_actual)
    assert_actual_in_range(psychic, psychic_actual)
    assert shock_actual > psychic_actual


# --- "-ate" abilities and Liquid Voice -----------------------------------------------------


def test_pixilate_changes_type_power_and_effectiveness() -> None:
    # Normal Body Slam becomes Fairy (x2 into Dragon/Flying Dragonite) at 1.2x power.
    attacker_set = pokeset(
        "Garchomp", ["bodyslam"], nature="Adamant", sp={"hp": 30, "atk": 32, "spe": 4}, ability="Pixilate"
    )
    plain_set = pokeset(
        "Garchomp", ["bodyslam"], nature="Adamant", sp={"hp": 30, "atk": 32, "spe": 4}, ability="Rough Skin"
    )
    defender_set = pokeset("Dragonite", ["splash"], nature="Bold", sp={"hp": 32, "def": 32}, ability="Inner Focus")
    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 32, "spe": 4}, nature="adamant", ability="pixilate")
    plain_attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 32, "spe": 4}, nature="adamant", ability="roughskin")
    defender = PokemonState("dragonite", sp_spread={"hp": 32, "def": 32}, nature="bold", ability="innerfocus")
    field = FieldState(is_doubles=False)

    _, actual = _run_single_hit(attacker_set, defender_set, "bodyslam")
    _, plain_actual = _run_single_hit(plain_set, defender_set, "bodyslam")
    calc = damage_range(attacker, defender, "bodyslam", field)
    plain = damage_range(plain_attacker, defender, "bodyslam", field)
    assert calc.breakdown["move_type"] == "Fairy"
    assert calc.breakdown["type_effectiveness"] == 2.0
    assert calc.breakdown["base_power"] == 102  # 85 * 4915 / 4096
    assert_actual_in_range(calc, actual)
    assert_actual_in_range(plain, plain_actual)


def test_aerilate_gets_stab_on_the_new_type_and_skips_excluded_moves() -> None:
    attacker_set = pokeset(
        "Salamence", ["bodyslam"], nature="Adamant", sp={"hp": 30, "atk": 32, "spe": 4}, ability="Aerilate"
    )
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    attacker = PokemonState("salamence", sp_spread={"hp": 30, "atk": 32, "spe": 4}, nature="adamant", ability="aerilate")
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    _, actual = _run_single_hit(attacker_set, defender_set, "bodyslam")
    calc = damage_range(attacker, defender, "bodyslam", FieldState(is_doubles=False))
    assert calc.breakdown["move_type"] == "Flying"
    assert calc.breakdown["stab"] == 1.5  # Salamence is Dragon/Flying
    assert_actual_in_range(calc, actual)
    # Weather Ball keeps its (weather-driven) type: never rewritten by an -ate ability.
    assert (
        damage_range(attacker, defender, "weatherball", FieldState(is_doubles=False)).breakdown["move_type"]
        == "Normal"
    )


def test_normal_move_made_fairy_is_not_immune_for_a_ghost() -> None:
    attacker_set = pokeset(
        "Garchomp", ["bodyslam"], nature="Adamant", sp={"hp": 30, "atk": 32, "spe": 4}, ability="Pixilate"
    )
    defender_set = pokeset("Gengar", ["splash"], nature="Bold", sp={"hp": 32, "def": 32}, ability="Cursed Body")
    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 32, "spe": 4}, nature="adamant", ability="pixilate")
    defender = PokemonState("gengar", sp_spread={"hp": 32, "def": 32}, nature="bold", ability="cursedbody")
    _, actual = _run_single_hit(attacker_set, defender_set, "bodyslam")
    calc = damage_range(attacker, defender, "bodyslam", FieldState(is_doubles=False))
    assert calc.breakdown["immune"] is False
    assert_actual_in_range(calc, actual)


def test_liquid_voice_turns_sound_moves_into_water() -> None:
    attacker_set = pokeset(
        "Primarina", ["hypervoice"], nature="Modest", sp={"hp": 30, "spa": 32, "spe": 4}, ability="Liquid Voice"
    )
    defender_set = pokeset("Heatran", ["splash"], nature="Calm", sp={"hp": 32, "spd": 32})
    attacker = PokemonState("primarina", sp_spread={"hp": 30, "spa": 32, "spe": 4}, nature="modest", ability="liquidvoice")
    defender = PokemonState("heatran", sp_spread={"hp": 32, "spd": 32}, nature="calm")
    _, actual = _run_single_hit(attacker_set, defender_set, "hypervoice")
    calc = damage_range(attacker, defender, "hypervoice", FieldState(is_doubles=False))
    assert calc.breakdown["move_type"] == "Water"
    assert calc.breakdown["type_effectiveness"] == 2.0
    assert calc.breakdown["base_power"] == 90  # no power boost
    assert_actual_in_range(calc, actual)


# --- status / screens ------------------------------------------------------------------


def test_burn_halves_physical_damage() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(
        attacker_set, defender_set, "earthquake", setup_evals=("eval p1active.setStatus('brn')",)
    )

    attacker = PokemonState(
        "garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant", status="brn"
    )
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["burn_modifier"] == 0.5
    assert_actual_in_range(result, actual)


def test_reflect_halves_physical_damage_singles() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(
        attacker_set, defender_set, "earthquake", setup_evals=("eval p2.addSideCondition('reflect', 'debug')",)
    )

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    field = FieldState(screens=frozenset({"reflect"}), is_doubles=False)
    result = damage_range(attacker, defender, "earthquake", field)
    assert result.breakdown["final_multiplier"] == pytest.approx(0.5)
    assert_actual_in_range(result, actual)


def test_light_screen_two_thirds_multiplier_in_doubles() -> None:
    p1_team = [
        pokeset(
            "Torkoal", ["flamethrower"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="White Smoke"
        ),
        pokeset("Whimsicott", ["protect"], nature="Timid", sp={"hp": 32, "spe": 32}, ability="Prankster"),
    ]
    p2_team = [
        pokeset("Feraligatr", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Torrent"),
        pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Prankster"),
    ]
    commands = [
        "p1 team 12",
        "p2 team 12",
        "eval battle.sides[1].addSideCondition('lightscreen', 'debug')",
        "p1 move flamethrower 1, move protect",
        "p2 move splash, move splash",
    ]
    result = run_scenario(DOUBLES, p1_team, p2_team, commands)
    actual = first_damage_delta(result["log"], "p2a")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("feraligatr", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    field = FieldState(screens=frozenset({"lightscreen"}), is_doubles=True)
    result_calc = damage_range(attacker, defender, "flamethrower", field)
    assert result_calc.breakdown["final_multiplier"] == pytest.approx(2732 / 4096)
    assert_actual_in_range(result_calc, actual)


# --- items -----------------------------------------------------------------------------


def test_life_orb_boosts_damage() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32},
        ability="Rough Skin", item="Life Orb",
    )
    # Blissey (huge HP, Normal-typed so neutral to Ground) rather than Klefki here --
    # Life Orb's 1.3x on top of an already-super-effective Earthquake would one-shot
    # Klefki's fixed 164 max HP (Stat Points cap HP investment at 32, so Klefki can't be
    # made bulkier), and a fainted `-damage` line reports `0 fnt` instead of the real
    # remaining-HP delta, which breaks the ground-truth comparison.
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "earthquake")

    attacker = PokemonState(
        "garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant", item="lifeorb"
    )
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["final_multiplier"] == pytest.approx(5324 / 4096)
    assert_actual_in_range(result, actual)


def test_type_boost_item_charcoal() -> None:
    attacker_set = pokeset(
        "Torkoal", ["flamethrower"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2},
        ability="White Smoke", item="Charcoal",
    )
    defender_set = pokeset("Feraligatr", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "flamethrower")

    attacker = PokemonState(
        "torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest", item="charcoal"
    )
    defender = PokemonState("feraligatr", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "flamethrower", FieldState(is_doubles=False))
    # the engine rounds the 4096ths modifier (108), it does not floor it (107)
    assert result.breakdown["base_power"] == 108
    assert_actual_in_range(result, actual)


def test_expert_belt_boosts_only_super_effective_hits() -> None:
    # Ember, not Flamethrower -- see test_special_stab_double_super_effective's comment
    # (a 4x-effective STAB Flamethrower + Expert Belt's own 1.2x one-shots Scizor).
    attacker_set = pokeset(
        "Torkoal", ["ember"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2},
        ability="White Smoke", item="Expert Belt",
    )
    defender_set = pokeset("Scizor", ["splash"], nature="Calm", sp={"hp": 32, "spd": 32, "def": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "ember")

    attacker = PokemonState(
        "torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest", item="expertbelt"
    )
    defender = PokemonState("scizor", sp_spread={"hp": 32, "spd": 32, "def": 2}, nature="calm")
    result = damage_range(attacker, defender, "ember", FieldState(is_doubles=False))
    assert result.breakdown["final_multiplier"] == pytest.approx(4915 / 4096)
    assert_actual_in_range(result, actual)


# --- variable base power moves (Weather Ball / Water Spout / Electro Ball / Gyro Ball /
# weight-based moves -- see `vgc.damage._variable_base_power`) --------------------------


def test_weather_ball_in_sun_on_charizard_y() -> None:
    # The flagship case this whole feature exists for: Charizard-Y's own ability is
    # Drought (data/champions/species.json), so forcing "Drought" onto the base Charizard
    # here (same on-switch-in-triggers-sun trick as test_weather_rain_boosts_water_move's
    # Drizzle) is not even a legality bypass -- it's Charizard-Y's real ability, just
    # applied one turn before it mega evolves so sun is already active when Weather Ball
    # (now 100 BP Fire-type) resolves: sun's 1.5x Fire boost AND this Pokemon's own Fire
    # STAB both stack on top of the doubled base power.
    attacker_set = pokeset(
        "Charizard", ["weatherball"], nature="Modest", sp={"hp": 32, "spa": 32, "spe": 2},
        ability="Drought", item="Charizardite Y",
    )
    # Blissey (huge HP, Normal-typed -- neutral to Fire) rather than a squishier mon, same
    # anti-faint reasoning as test_life_orb_boosts_damage.
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    log, actual = _run_single_hit(attacker_set, defender_set, "weatherball mega")
    assert any("|-mega|" in line for line in log), "expected Charizard-Y to mega evolve"

    attacker = PokemonState("charizardmegay", sp_spread={"hp": 32, "spa": 32, "spe": 2}, nature="modest")
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "weatherball", FieldState(weather="sun", is_doubles=False))
    assert result.breakdown["base_power"] == 100
    assert result.breakdown["stab"] == 1.5
    assert result.breakdown["weather_modifier"] == 1.5
    assert_actual_in_range(result, actual)


def test_weather_ball_in_rain_changes_type_to_water() -> None:
    attacker_set = pokeset(
        "Charizard", ["weatherball"], nature="Modest", sp={"hp": 32, "spa": 32, "spe": 2}, ability="Drizzle"
    )
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "weatherball")

    attacker = PokemonState("charizard", sp_spread={"hp": 32, "spa": 32, "spe": 2}, nature="modest")
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "weatherball", FieldState(weather="rain", is_doubles=False))
    assert result.breakdown["base_power"] == 100
    assert result.breakdown["stab"] == 1.0  # base Charizard is Fire/Flying, not Water
    assert result.breakdown["weather_modifier"] == 1.5  # rain boosts the now-Water-type move
    assert_actual_in_range(result, actual)


def test_water_spout_at_full_hp() -> None:
    attacker_set = pokeset(
        "Feraligatr", ["waterspout"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="Torrent"
    )
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "waterspout")

    attacker = PokemonState("feraligatr", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "waterspout", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] == 150
    assert_actual_in_range(result, actual)


def test_water_spout_at_half_hp() -> None:
    attacker_set = pokeset(
        "Feraligatr", ["waterspout"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="Torrent"
    )
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(
        attacker_set, defender_set, "waterspout",
        setup_evals=("eval p1active.sethp(Math.floor(p1active.maxhp / 2))",),
    )

    attacker = PokemonState("feraligatr", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    max_hp = attacker.max_hp()
    attacker.current_hp = max_hp // 2
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "waterspout", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] == (150 * (max_hp // 2)) // max_hp
    assert result.breakdown["base_power"] < 150
    assert_actual_in_range(result, actual)


def test_gyro_ball_slow_attacker_vs_fast_target() -> None:
    # Torkoal (base 20 Spe, 0 Speed SP, Brave -10%) vs. a maximally Speed-invested Jolly
    # Garchomp -- a large enough gap that Gyro Ball lands well above its 50 BP midpoint.
    attacker_set = pokeset(
        "Torkoal", ["gyroball"], nature="Brave", sp={"hp": 32, "atk": 32, "def": 2}, ability="White Smoke"
    )
    defender_set = pokeset("Garchomp", ["splash"], nature="Jolly", sp={"hp": 30, "spe": 32}, ability="Rough Skin")
    _, actual = _run_single_hit(attacker_set, defender_set, "gyroball")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "atk": 32, "def": 2}, nature="brave")
    defender = PokemonState("garchomp", sp_spread={"hp": 30, "spe": 32}, nature="jolly")
    result = damage_range(attacker, defender, "gyroball", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] > 100  # slow attacker vs. a much faster target
    assert_actual_in_range(result, actual)


def test_electro_ball_fast_attacker_vs_slow_target() -> None:
    # Mirror of the Gyro Ball case above: a maximally Speed-invested Timid Garchomp vs.
    # Torkoal (0 Speed SP, Brave -10%) is a large enough ratio to hit Electro Ball's top
    # (150 BP) bracket.
    attacker_set = pokeset(
        "Garchomp", ["electroball"], nature="Timid", sp={"hp": 30, "spa": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset("Torkoal", ["splash"], nature="Brave", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "electroball")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "spa": 4, "spe": 32}, nature="timid")
    defender = PokemonState("torkoal", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="brave")
    result = damage_range(attacker, defender, "electroball", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] >= 120  # fast attacker vs. a much slower target
    assert_actual_in_range(result, actual)


def test_grass_knot_on_a_heavy_target() -> None:
    # Dragonite (210 kg = 2100 hg) clears the top weight tier -> 120 BP.
    attacker_set = pokeset(
        "Torkoal", ["grassknot"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="White Smoke"
    )
    defender_set = pokeset("Dragonite", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "grassknot")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("dragonite", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "grassknot", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] == 120
    assert_actual_in_range(result, actual)


def test_heavy_slam_by_weight_ratio() -> None:
    # Dragonite (2100 hg) vs. Klefki (30 hg): ratio ~70 -> the top 120 BP tier.
    attacker_set = pokeset(
        "Dragonite", ["heavyslam"], nature="Adamant", sp={"hp": 32, "atk": 32, "spe": 2}
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "heavyslam")

    attacker = PokemonState("dragonite", sp_spread={"hp": 32, "atk": 32, "spe": 2}, nature="adamant")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "heavyslam", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] == 120
    assert_actual_in_range(result, actual)


# --- mega forme --------------------------------------------------------------------------


def test_mega_forme_attacker() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32},
        ability="Rough Skin", item="Garchompite",
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    log, actual = _run_single_hit(attacker_set, defender_set, "earthquake mega")
    assert any("|-mega|" in line for line in log), "expected a mega evolution to occur"

    # Stats/ability/types after mega evolving come from the mega forme's own species
    # entry (garchompmega), same Stat Points/nature as the base forme (see CLAUDE.md).
    attacker = PokemonState(
        "garchompmega", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant", ability="sandforce"
    )
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert_actual_in_range(result, actual)


# --- ability-based type immunities ------------------------------------------------------


def test_water_absorb_immunity() -> None:
    attacker_set = pokeset(
        "Garchomp", ["waterfall"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset(
        "Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Water Absorb"
    )
    log = _run_single_hit_expect_immune(attacker_set, defender_set, "waterfall")
    assert any("-immune" in line for line in log)

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState(
        "klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="waterabsorb"
    )
    result = damage_range(attacker, defender, "waterfall", FieldState(is_doubles=False))
    assert result.breakdown["immune"] is True
    assert result.min_damage == 0 and result.max_damage == 0


def test_levitate_immunity() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset(
        "Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Levitate"
    )
    log = _run_single_hit_expect_immune(attacker_set, defender_set, "earthquake")
    assert any("-immune" in line for line in log)

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState(
        "klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="levitate"
    )
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["immune"] is True


# --- other whitelisted abilities --------------------------------------------------------


def test_multiscale_halves_damage_at_full_hp() -> None:
    attacker_set = pokeset(
        "Torkoal", ["icebeam"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="White Smoke"
    )
    defender_set = pokeset(
        "Dragonite", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Multiscale"
    )
    _, actual = _run_single_hit(attacker_set, defender_set, "icebeam")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState(
        "dragonite", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="multiscale"
    )
    result = damage_range(attacker, defender, "icebeam", FieldState(is_doubles=False))
    assert result.breakdown["final_multiplier"] == pytest.approx(0.5)
    assert_actual_in_range(result, actual)


def test_solid_rock_reduces_super_effective_damage() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset(
        "Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Solid Rock"
    )
    _, actual = _run_single_hit(attacker_set, defender_set, "earthquake")

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState(
        "klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="solidrock"
    )
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["final_multiplier"] == pytest.approx(0.75)
    assert_actual_in_range(result, actual)


def test_tinted_lens_boosts_resisted_damage() -> None:
    attacker_set = pokeset(
        "Garchomp", ["icebeam"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2},
        ability="Tinted Lens", item="Wise Glasses",
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "icebeam")

    attacker = PokemonState(
        "garchomp", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest",
        ability="tintedlens", item="wiseglasses",
    )
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "icebeam", FieldState(is_doubles=False))
    assert result.breakdown["type_effectiveness"] == 0.5
    assert result.breakdown["final_multiplier"] == pytest.approx(2.0)
    assert_actual_in_range(result, actual)


def test_thick_fat_halves_fire_damage() -> None:
    attacker_set = pokeset(
        "Torkoal", ["flamethrower"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="White Smoke"
    )
    defender_set = pokeset(
        "Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Thick Fat"
    )
    _, actual = _run_single_hit(attacker_set, defender_set, "flamethrower")

    attacker = PokemonState("torkoal", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState(
        "klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="thickfat"
    )
    result = damage_range(attacker, defender, "flamethrower", FieldState(is_doubles=False))
    # Thick Fat halves the ATTACKER's stat (onSourceModifyAtk), not the final damage
    assert result.breakdown["final_multiplier"] == pytest.approx(1.0)
    assert_actual_in_range(result, actual)


def test_huge_power_doubles_attack_stat() -> None:
    attacker_set = pokeset(
        "Azumarill", ["waterfall"], nature="Adamant", sp={"hp": 32, "atk": 32, "spe": 2}, ability="Huge Power"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "waterfall")

    attacker = PokemonState(
        "azumarill", sp_spread={"hp": 32, "atk": 32, "spe": 2}, nature="adamant", ability="hugepower"
    )
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "waterfall", FieldState(is_doubles=False))
    assert_actual_in_range(result, actual)


def test_technician_boosts_low_power_move() -> None:
    attacker_set = pokeset(
        "Scizor", ["quickattack"], nature="Adamant", sp={"hp": 32, "atk": 32, "spe": 2}, ability="Technician"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "quickattack")

    attacker = PokemonState(
        "scizor", sp_spread={"hp": 32, "atk": 32, "spe": 2}, nature="adamant", ability="technician"
    )
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "quickattack", FieldState(is_doubles=False))
    assert result.breakdown["base_power"] == 60  # 40 * 1.5, Technician's <=60bp threshold
    assert_actual_in_range(result, actual)


def test_adaptability_boosts_stab_to_double() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Adaptability"
    )
    # Blissey (huge HP) rather than Klefki -- see test_life_orb_boosts_damage's comment;
    # Adaptability's 2x STAB is strong enough to KO Klefki's fixed 164 max HP here too.
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(attacker_set, defender_set, "earthquake")

    attacker = PokemonState(
        "garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant", ability="adaptability"
    )
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["stab"] == 2.0
    assert_actual_in_range(result, actual)


def test_guts_boosts_attack_when_statused() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Guts"
    )
    # Blissey (huge HP) rather than Klefki -- see test_life_orb_boosts_damage's comment;
    # Guts' 1.5x Atk on top of an already-super-effective Earthquake is strong enough to
    # KO Klefki's fixed 164 max HP here too.
    defender_set = pokeset("Blissey", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    # Paralysis, not burn -- isolates Guts' Atk boost from burn's (Guts-negated) halving.
    _, actual = _run_single_hit(
        attacker_set, defender_set, "earthquake", setup_evals=("eval p1active.setStatus('par')",)
    )

    attacker = PokemonState(
        "garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant", ability="guts", status="par"
    )
    defender = PokemonState("blissey", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["attack_value"] == int(169 * 1.5)
    assert_actual_in_range(result, actual)


# --- terrain -----------------------------------------------------------------------------


def test_electric_terrain_boosts_grounded_attacker() -> None:
    attacker_set = pokeset(
        "Garchomp", ["thunderbolt"], nature="Modest", sp={"hp": 32, "spa": 32, "spd": 2}, ability="Rough Skin"
    )
    defender_set = pokeset("Feraligatr", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(
        attacker_set, defender_set, "thunderbolt", setup_evals=("eval battle.field.setTerrain('electricterrain', 'debug')",)
    )

    attacker = PokemonState("garchomp", sp_spread={"hp": 32, "spa": 32, "spd": 2}, nature="modest")
    defender = PokemonState("feraligatr", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "thunderbolt", FieldState(terrain="electric", is_doubles=False))
    assert result.breakdown["terrain_modifier"] == 1.3
    assert_actual_in_range(result, actual)


def test_misty_terrain_halves_dragon_move_on_grounded_defender() -> None:
    attacker_set = pokeset(
        "Garchomp", ["dragonclaw"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset("Feraligatr", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    _, actual = _run_single_hit(
        attacker_set, defender_set, "dragonclaw", setup_evals=("eval battle.field.setTerrain('mistyterrain', 'debug')",)
    )

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState("feraligatr", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")
    result = damage_range(attacker, defender, "dragonclaw", FieldState(terrain="misty", is_doubles=False))
    assert result.breakdown["terrain_modifier"] == 0.5
    assert_actual_in_range(result, actual)


# --- Wonder Guard (no legal holder in this mod -- see report; ability is still
# implemented and exercised here via the same validation-bypass trick as everything
# else in this file) --------------------------------------------------------------------


def test_wonder_guard_blocks_non_super_effective_hit() -> None:
    attacker_set = pokeset(
        "Garchomp", ["waterfall"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset(
        "Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Wonder Guard"
    )
    log = _run_single_hit_expect_immune(attacker_set, defender_set, "waterfall")
    assert any("-immune" in line for line in log)

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState(
        "klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="wonderguard"
    )
    result = damage_range(attacker, defender, "waterfall", FieldState(is_doubles=False))
    assert result.breakdown["immune"] is True


def test_wonder_guard_allows_super_effective_hit() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake"], nature="Adamant", sp={"hp": 30, "atk": 4, "spe": 32}, ability="Rough Skin"
    )
    defender_set = pokeset(
        "Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2}, ability="Wonder Guard"
    )
    _, actual = _run_single_hit(attacker_set, defender_set, "earthquake")
    assert actual > 0

    attacker = PokemonState("garchomp", sp_spread={"hp": 30, "atk": 4, "spe": 32}, nature="adamant")
    defender = PokemonState(
        "klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold", ability="wonderguard"
    )
    result = damage_range(attacker, defender, "earthquake", FieldState(is_doubles=False))
    assert result.breakdown["immune"] is False
    assert_actual_in_range(result, actual)


# --- Fur Coat on Psyshock; Grassy Glide vs priority-block abilities ---------------------------


def test_fur_coat_doubles_defense_for_special_move_that_targets_defense() -> None:
    attacker_set = pokeset("Gardevoir", ["psyshock", "psychic"], nature="Modest", sp={"hp": 32, "spa": 32}, ability="Trace")
    defender_set = pokeset("Furfrou", ["splash"], nature="Bold", sp={"hp": 32, "def": 2, "spd": 32}, ability="Fur Coat")
    attacker = PokemonState("gardevoir", sp_spread={"hp": 32, "spa": 32}, nature="modest")
    defender = PokemonState(
        "furfrou", sp_spread={"hp": 32, "def": 2, "spd": 32}, nature="bold", ability="furcoat"
    )
    field = FieldState(is_doubles=False)

    _, shock_actual = _run_single_hit(attacker_set, defender_set, "psyshock")
    _, psychic_actual = _run_single_hit(attacker_set, defender_set, "psychic")
    assert_actual_in_range(damage_range(attacker, defender, "psyshock", field), shock_actual)
    assert_actual_in_range(damage_range(attacker, defender, "psychic", field), psychic_actual)


def test_grassy_glide_is_blocked_by_armor_tail_in_grassy_terrain_only() -> None:
    attacker_set = pokeset("Rillaboom", ["grassyglide"], nature="Adamant", sp={"atk": 32}, ability="Grassy Surge")
    defender_set = pokeset("Farigiraf", ["splash"], nature="Bold", sp={"hp": 32}, ability="Armor Tail")
    attacker = PokemonState("rillaboom", sp_spread={"atk": 32}, nature="adamant", ability="grassysurge")
    defender = PokemonState("farigiraf", sp_spread={"hp": 32}, nature="bold", ability="armortail")

    # Grassy Surge sets grassy terrain on entry: Grassy Glide gets +1 and Armor Tail stops it.
    log = _run_single_hit_expect_immune(attacker_set, defender_set, "grassyglide")
    assert not any("|-damage|p2a" in line for line in log)
    blocked = damage_range(attacker, defender, "grassyglide", FieldState(terrain="grassy", is_doubles=False))
    assert blocked.breakdown["reason"] == "priority_block"
    open_field = damage_range(attacker, defender, "grassyglide", FieldState(is_doubles=False))
    assert open_field.max_damage > 0


# --- Reg M-D items, abilities, and variable base-power moves -------------------------------


def test_choice_band_boosts_physical_only() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake", "earthpower"], nature="Naive", sp={"atk": 32, "spa": 32}, item="Choice Band"
    )
    defender_set = pokeset(
        "Furfrou", ["splash"], nature="Bold", sp={"hp": 32, "def": 17, "spd": 17}, ability="Run Away"
    )
    attacker = PokemonState("garchomp", sp_spread={"atk": 32, "spa": 32}, nature="naive", item="choiceband")
    defender = PokemonState(
        "furfrou", sp_spread={"hp": 32, "def": 17, "spd": 17}, nature="bold", ability="runaway"
    )
    field = FieldState(is_doubles=False)

    _, phys_actual = _run_single_hit(attacker_set, defender_set, "earthquake")
    _, spec_actual = _run_single_hit(attacker_set, defender_set, "earthpower")
    assert_actual_in_range(damage_range(attacker, defender, "earthquake", field), phys_actual)
    assert_actual_in_range(damage_range(attacker, defender, "earthpower", field), spec_actual)


def test_choice_specs_boosts_special_only() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake", "earthpower"], nature="Naive", sp={"atk": 32, "spa": 32}, item="Choice Specs"
    )
    defender_set = pokeset(
        "Furfrou", ["splash"], nature="Bold", sp={"hp": 32, "def": 17, "spd": 17}, ability="Run Away"
    )
    attacker = PokemonState("garchomp", sp_spread={"atk": 32, "spa": 32}, nature="naive", item="choicespecs")
    defender = PokemonState(
        "furfrou", sp_spread={"hp": 32, "def": 17, "spd": 17}, nature="bold", ability="runaway"
    )
    field = FieldState(is_doubles=False)

    _, phys_actual = _run_single_hit(attacker_set, defender_set, "earthquake")
    _, spec_actual = _run_single_hit(attacker_set, defender_set, "earthpower")
    assert_actual_in_range(damage_range(attacker, defender, "earthquake", field), phys_actual)
    assert_actual_in_range(damage_range(attacker, defender, "earthpower", field), spec_actual)


def test_assault_vest_boosts_defender_spd_only() -> None:
    attacker_set = pokeset(
        "Garchomp", ["earthquake", "earthpower"], nature="Naive", sp={"atk": 32, "spa": 32}, ability="Rough Skin"
    )
    defender_set = pokeset(
        "Furfrou", ["tackle"], nature="Calm", sp={"hp": 32, "def": 17, "spd": 17}, ability="Run Away", item="Assault Vest"
    )
    attacker = PokemonState("garchomp", sp_spread={"atk": 32, "spa": 32}, nature="naive")
    defender = PokemonState(
        "furfrou", sp_spread={"hp": 32, "def": 17, "spd": 17}, nature="calm", ability="runaway", item="assaultvest"
    )
    field = FieldState(is_doubles=False)

    phys_result = run_scenario(
        SINGLES, [attacker_set], [defender_set], ["p1 team 1", "p2 team 1", "p1 move earthquake", "p2 move tackle"]
    )
    spec_result = run_scenario(
        SINGLES, [attacker_set], [defender_set], ["p1 team 1", "p2 team 1", "p1 move earthpower", "p2 move tackle"]
    )
    phys_actual = first_damage_delta(phys_result["log"], "p2a")
    spec_actual = first_damage_delta(spec_result["log"], "p2a")
    assert_actual_in_range(damage_range(attacker, defender, "earthquake", field), phys_actual)
    assert_actual_in_range(damage_range(attacker, defender, "earthpower", field), spec_actual)


def test_toxic_boost_doubles_physical_power_when_poisoned() -> None:
    attacker_set = pokeset(
        "Zangoose", ["facade", "snore"], nature="Adamant", sp={"atk": 32}, ability="Toxic Boost"
    )
    defender_set = pokeset("Klefki", ["splash"], nature="Bold", sp={"hp": 32, "def": 32, "spd": 2})
    field = FieldState(is_doubles=False)

    _, psn_phys = _run_single_hit(
        attacker_set, defender_set, "facade", setup_evals=("eval p1active.setStatus('psn')",)
    )
    _, tox_phys = _run_single_hit(
        attacker_set, defender_set, "facade", setup_evals=("eval p1active.setStatus('tox')",)
    )
    _, healthy_phys = _run_single_hit(attacker_set, defender_set, "facade")

    psn_state = PokemonState("zangoose", sp_spread={"atk": 32}, nature="adamant", ability="toxicboost", status="psn")
    tox_state = PokemonState("zangoose", sp_spread={"atk": 32}, nature="adamant", ability="toxicboost", status="tox")
    healthy_state = PokemonState("zangoose", sp_spread={"atk": 32}, nature="adamant", ability="toxicboost")
    defender = PokemonState("klefki", sp_spread={"hp": 32, "def": 32, "spd": 2}, nature="bold")

    psn_range = damage_range(psn_state, defender, "facade", field)
    tox_range = damage_range(tox_state, defender, "facade", field)
    healthy_range = damage_range(healthy_state, defender, "facade", field)
    assert_actual_in_range(psn_range, psn_phys)
    assert_actual_in_range(tox_range, tox_phys)
    assert_actual_in_range(healthy_range, healthy_phys)
    assert psn_range.max_damage > healthy_range.max_damage * 3


def test_dragon_energy_scales_with_attacker_hp() -> None:
    attacker_set = pokeset("Dragonite", ["dragonenergy"], nature="Modest", sp={"hp": 32, "spa": 32})
    defender_set = pokeset("Torkoal", ["splash"], nature="Calm", sp={"hp": 32, "spd": 32})
    field = FieldState(is_doubles=False)

    _, full_actual = _run_single_hit(attacker_set, defender_set, "dragonenergy")
    _, half_actual = _run_single_hit(
        attacker_set,
        defender_set,
        "dragonenergy",
        setup_evals=("eval p1active.sethp(Math.floor(p1active.maxhp / 2))",),
    )

    full_attacker = PokemonState("dragonite", sp_spread={"hp": 32, "spa": 32}, nature="modest")
    half_hp = full_attacker.max_hp() // 2
    half_attacker = PokemonState(
        "dragonite", sp_spread={"hp": 32, "spa": 32}, nature="modest", current_hp=half_hp
    )
    defender = PokemonState("torkoal", sp_spread={"hp": 32, "spd": 32}, nature="calm")
    assert_actual_in_range(damage_range(full_attacker, defender, "dragonenergy", field), full_actual)
    assert_actual_in_range(damage_range(half_attacker, defender, "dragonenergy", field), half_actual)


def test_crush_grip_scales_with_target_hp() -> None:
    attacker_set = pokeset("Garchomp", ["crushgrip"], nature="Adamant", sp={"atk": 32})
    defender_set = pokeset("Torkoal", ["splash"], nature="Bold", sp={"hp": 32, "def": 32})
    field = FieldState(is_doubles=False)

    _, full_actual = _run_single_hit(attacker_set, defender_set, "crushgrip")
    _, half_actual = _run_single_hit(
        attacker_set,
        defender_set,
        "crushgrip",
        setup_evals=("eval p2active.sethp(Math.floor(p2active.maxhp / 2))",),
    )

    attacker = PokemonState("garchomp", sp_spread={"atk": 32}, nature="adamant")
    full_def = PokemonState("torkoal", sp_spread={"hp": 32, "def": 32}, nature="bold")
    half_hp = full_def.max_hp() // 2
    half_def = PokemonState("torkoal", sp_spread={"hp": 32, "def": 32}, nature="bold", current_hp=half_hp)
    # `first_damage_delta` measures drop from switch max_hp; subtract the silent eval HP loss.
    half_hit = half_actual - (full_def.max_hp() - half_hp)
    assert_actual_in_range(damage_range(attacker, full_def, "crushgrip", field), full_actual)
    assert_actual_in_range(damage_range(attacker, half_def, "crushgrip", field), half_hit)


def test_flash_fire_boosts_fire_moves() -> None:
    attacker_set = pokeset("Torkoal", ["flamethrower"], nature="Modest", sp={"spa": 32}, ability="Flash Fire")
    defender_set = pokeset("Furfrou", ["splash"], nature="Calm", sp={"hp": 32, "spd": 32})
    field = FieldState(is_doubles=False)

    _, boosted_actual = _run_single_hit(
        attacker_set,
        defender_set,
        "flamethrower",
        setup_evals=("eval p1active.addVolatile('flashfire')",),
    )
    _, base_actual = _run_single_hit(attacker_set, defender_set, "flamethrower")

    boosted = PokemonState("torkoal", sp_spread={"spa": 32}, nature="modest", ability="flashfire", flash_fire=True)
    unboosted = PokemonState("torkoal", sp_spread={"spa": 32}, nature="modest", ability="flashfire", flash_fire=False)
    defender = PokemonState("furfrou", sp_spread={"hp": 32, "spd": 32}, nature="calm")
    boosted_range = damage_range(boosted, defender, "flamethrower", field)
    base_range = damage_range(unboosted, defender, "flamethrower", field)
    assert_actual_in_range(boosted_range, boosted_actual)
    assert_actual_in_range(base_range, base_actual)
    assert boosted_range.max_damage > base_range.max_damage
