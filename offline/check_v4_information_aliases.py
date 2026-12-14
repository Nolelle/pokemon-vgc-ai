#!/usr/bin/env python3
"""Reproduce three v4 information collisions and one search-encoder mismatch."""

from __future__ import annotations

import json

import numpy as np
import pikapro
from pikapro import rl

from vgc.battle_memory import BattleMemory, TurnMemory

FORMAT = "championsvgc"
V4_SIZE = 1208
WEATHER_TURNS_COL = 12 * 95 + 2 * 20 + 7
OWN_TEAM = (
    "Whimsicott|||Prankster|Encore,Tailwind,Moonblast,Protect|Timid|2,,,32,,32||||50|]"
    "Gengar||AirBalloon|CursedBody|NastyPlot,ShadowBall,WillOWisp,Protect|Modest|32,,,32,,2||||50|]"
    "Rillaboom|||GrassySurge|GrassyGlide,WoodHammer,Uturn,Protect|Adamant|32,32,2,,,||||50|]"
    "Incineroar|||Blaze|FakeOut,FlareBlitz,PartingShot,Protect|Careful|32,,16,,18,||||50|]"
    "Gholdengo|||GoodAsGold|MakeItRain,ShadowBall,NastyPlot,Protect|Modest|2,,,32,,32||||50|]"
    "Dragonite|||Multiscale|DragonClaw,ExtremeSpeed,Protect,Tailwind|Adamant|32,32,,,,2||||50|"
)
FOE_TEAM = (
    "Excadrill|||SandRush|HighHorsepower,BrickBreak,IronHead,Protect|Jolly|,32,,,2,32||||50|]"
    "Pelipper|||KeenEye|Tailwind,WeatherBall,Hurricane,Protect|Modest|2,,,32,,32||||50|]"
    "Umbreon|||InnerFocus|Protect,Moonlight,Snarl,FoulPlay|Calm|32,,16,,18,||||50|]"
    "Milotic|||MarvelScale|Protect,Scald,Recover,IcyWind|Bold|32,,32,2,,,||||50|]"
    "Annihilape|||Defiant|CloseCombat,RageFist,Taunt,Protect|Adamant|32,32,,,,2||||50|]"
    "Arcanine|||Intimidate|FlareBlitz,ExtremeSpeed,WillOWisp,Protect|Adamant|32,32,,,,2||||50|"
)


def leads(own_team: str, foe_team: str) -> pikapro.Battle:
    battle = pikapro.Battle(
        FORMAT, [own_team, foe_team], seed=(1, 2, 3, 4), players=["p1", "p2"], log=True
    )
    for side in (0, 1):
        battle.submit(side, "team 1234")
    return battle


def assert_same_v4_inputs(
    first: pikapro.Battle,
    second: pikapro.Battle,
    own_team: str,
    revealed: list[list[str]],
) -> None:
    """Each path agrees across histories. ChannelSession also agrees with the log encoder."""
    log_obs = first.encode_rich(0)
    assert log_obs.shape == (V4_SIZE,), "This witness targets the 1,208-float v4 schema"
    np.testing.assert_array_equal(log_obs, second.encode_rich(0))
    np.testing.assert_array_equal(
        first.encode_state_rich(0, foe_known_moves=revealed),
        second.encode_state_rich(0, foe_known_moves=revealed),
    )
    np.testing.assert_array_equal(first.slot_mask(0), second.slot_mask(0))
    assert first.legal_choices(0) == second.legal_choices(0)
    for battle in (first, second):
        channel = rl.ChannelSession(FORMAT, observation="rich", team=own_team, username="p1")
        channel.feed_many([*battle.log("p1"), "|request|" + battle.request_json(0)])
        np.testing.assert_array_equal(log_obs, channel.obs)


def check_encore() -> dict[str, str]:
    first, second = (leads(OWN_TEAM, FOE_TEAM) for _ in range(2))
    # Both moves are publicly revealed in turn order before their final uses are swapped.
    # Gengar's Air Balloon and Ghost type make it immune to both moves.
    for battle, moves in ((first, (1, 2, 1, 2)), (second, (1, 2, 2, 1))):
        for move in moves:
            battle.submit(0, "move 2, move 1")
            battle.submit(1, f"move {move} 2, move 1")

    assert_same_v4_inputs(
        first, second, OWN_TEAM, [["highhorsepower", "brickbreak"], ["tailwind"], [], [], [], []]
    )
    result = {}
    for label, battle, expected in (
        ("first_history", first, "brickbreak"),
        ("second_history", second, "highhorsepower"),
    ):
        # Both Excadrill choose Iron Head. Encore acts first and enforces a different move.
        battle.submit(0, "move 1 1, move 1")
        battle.submit(1, "move 3 1, move 1")
        active = json.loads(battle.request_json(1))["active"][0]
        enabled = [move["id"] for move in active["moves"] if not move["disabled"]]
        assert enabled == [expected]
        result[label] = enabled[0]
    return result


def check_speed() -> dict[str, int]:
    slow_team = FOE_TEAM.replace("Jolly|,32,,,2,32", "Brave|,32,,,32,2")
    first, second = leads(OWN_TEAM, FOE_TEAM), leads(OWN_TEAM, slow_team)
    # The private difference is invisible in both the public protocol and v4 before either acts.
    assert first.log("p1") == second.log("p1")
    assert_same_v4_inputs(first, second, OWN_TEAM, [[] for _ in range(6)])

    result = {}
    for battle, relation in ((first, "at_least"), (second, "at_most")):
        memory = BattleMemory("v4-speed-witness", our_role="p1")
        initial = battle.log("p1")
        memory.observe_protocol(line.split("|") for line in initial)
        our_speed = battle.request(0).pokemon[1].stats.spe
        memory.turns.append(
            TurnMemory(
                turn=1,
                our_active=("whimsicott", "gengar"),
                opponent_active=("excadrill", "pelipper"),
                our_hp={},
                opponent_hp={},
                weather=(),
                our_effective_speed={"gengar": our_speed},
            )
        )
        # High Horsepower and Nasty Plot have the same priority and cause no Speed changes.
        battle.submit(0, "move 4, move 1")
        battle.submit(1, "move 1 2, move 4")
        memory.observe_protocol(line.split("|") for line in battle.log("p1")[len(initial) :])
        bounds = [
            (obs.relation, obs.threshold)
            for obs in memory.speed_observations
            if obs.opponent_species == "excadrill"
        ]
        assert bounds == [(relation, our_speed)]
        result[relation] = our_speed

    assert first.log("p1") != second.log("p1")
    assert_same_v4_inputs(
        first, second, OWN_TEAM, [["highhorsepower"], ["protect"], [], [], [], []]
    )
    return result


def check_previous_failure() -> dict[str, int]:
    """Both histories end with Brick Break. Only the order of its targets changes."""
    foe = FOE_TEAM.replace("IronHead", "StompingTantrum")
    histories = []
    for targets in ((1, 2), (2, 1)):
        # This seed gives the same damage on both successful hits.
        battle = pikapro.Battle(
            FORMAT, [OWN_TEAM, foe], seed=(1, 2, 3, 3), players=["p1", "p2"], log=True
        )
        for side in (0, 1):
            battle.submit(side, "team 1234")
        for target in targets:
            battle.submit(0, "move 2, move 1")
            battle.submit(1, f"move 2 {target}, move 1")
        histories.append(battle)
    failed, hit = histories
    for battle, immune in ((failed, True), (hit, False)):
        log = battle.log("p1")
        last = log[log.index("|turn|2") :]
        assert any("|Brick Break|" in line for line in last)
        assert ("|-immune|p1b: Gengar" in last) is immune
    assert_same_v4_inputs(failed, hit, OWN_TEAM, [["brickbreak"], ["tailwind"], [], [], [], []])

    def health(state):
        condition = json.loads(state.request_json(0))["side"]["pokemon"][0]["condition"]
        return int(condition.partition("/")[0])

    result = {}
    assert health(failed) == health(hit)
    for history, label in ((failed, "after_immunity"), (hit, "after_hit")):
        # Fork both histories with identical future randomness.
        branch = history.fork(seed=(1, 2, 3, 4))
        branch.submit(0, "move 2, move 1")
        branch.submit(1, "move 3 1, move 1")
        result[label] = health(history) - health(branch)
    assert result["after_immunity"] > result["after_hit"] > 0
    return result


def check_hidden_weather_extender() -> dict[str, list[float]]:
    def rain_battle(item: str) -> pikapro.Battle:
        return leads(OWN_TEAM, FOE_TEAM.replace("Pelipper|||KeenEye", f"Pelipper||{item}|Drizzle"))

    standard, extended = rain_battle(""), rain_battle("DampRock")
    for battle in (standard, extended):
        for _ in range(3):
            battle.submit(0, "move 2, move 1")
            battle.submit(1, "move 1 2, move 1")

    # Turn 4 still looks the same to an actual player. The direct encoder's normalized
    # clock changes with hidden Damp Rock because it reads the simulator's remaining time.
    assert standard.log("p1") == extended.log("p1")
    np.testing.assert_array_equal(standard.encode_rich(0), extended.encode_rich(0))
    view = [battle.encode_rich(0)[WEATHER_TURNS_COL] for battle in (standard, extended)]
    direct = [battle.encode_state_rich(0)[WEATHER_TURNS_COL] for battle in (standard, extended)]
    np.testing.assert_allclose(view, [0.4, 0.4])
    np.testing.assert_allclose(direct, [0.4, 1.0])
    return {
        "public_view_normalized": [round(float(value), 1) for value in view],
        "direct_state_normalized": [round(float(value), 1) for value in direct],
    }


def main() -> None:
    report = {
        "encore_locked_move": check_encore(),
        "stomping_tantrum_damage": check_previous_failure(),
        "speed_evidence_thresholds": check_speed(),
        "turn_four_rain_no_item_vs_hidden_damp_rock": check_hidden_weather_extender(),
    }
    print(json.dumps(report, indent=2))
    print("PASS: identical v4 observations and own legal choices in all three history pairs")


if __name__ == "__main__":
    main()
