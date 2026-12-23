"""Unit tests for the live mirror's hidden-information beliefs.

`vgc.rl.live_mirror` rebuilds a public observation into a real Showdown battle, which
means it has to commit to values no player is ever told -- the opponent's Stat Points and
nature. These cover the belief layer that decides WHICH values it commits to, without
starting a Showdown worker; the end-to-end behaviour is covered by
`tests/test_exact_search.py`'s integration tests.
"""

from __future__ import annotations

import itertools
import logging
from pathlib import Path
from types import SimpleNamespace

import pytest
from poke_env.battle import Pokemon

from offline.audit_battle_state_beliefs import run_belief_audit
from vgc.battle_memory import BattleMemory, SpeedObservation
from vgc.config import REPO_ROOT
from vgc.damage import to_id
from vgc.data import load_species
from vgc.evaluator import ScoredOrder
from vgc.models import PolicyConfig
from vgc.rl.env import DEFAULT_SHOWDOWN_REPO
from vgc.rl.hidden_state import HiddenStateHypothesis
from vgc.rl.live_mirror import (
    LiveExactMirror,
    MirrorHypothesis,
    _bring_beliefs,
    _opponent_sets,
    _spread_beliefs,
    branch_sensitivity,
)
from vgc.sets import set_priors_for


def _battle(*species: str) -> SimpleNamespace:
    return SimpleNamespace(
        opponent_active_pokemon=[SimpleNamespace(species=name) for name in species]
    )


_TWO_SPREADS = [
    ({"atk": 32, "spe": 32}, "jolly", 0.75),
    ({"hp": 32, "def": 32}, "impish", 0.25),
]


@pytest.fixture
def fixed_spreads(monkeypatch):
    def fake(species_id, usage=None, limit=None):
        return _TWO_SPREADS[: limit or len(_TWO_SPREADS)]

    monkeypatch.setattr("vgc.rl.live_mirror.opponent_spread_hypotheses", fake)


def test_default_config_keeps_multiple_material_spread_possibilities(fixed_spreads) -> None:
    beliefs = _spread_beliefs(_battle("garchomp", "incineroar"), PolicyConfig())
    assert len(beliefs) == 2
    assert sum(weight for weight, _assignment in beliefs) == pytest.approx(1.0)
    assert all(0.0 < weight < 1.0 for weight, _assignment in beliefs)


def test_raising_the_cap_produces_a_real_distribution(fixed_spreads) -> None:
    config = PolicyConfig(exact_search_spread_hypotheses=4)
    beliefs = _spread_beliefs(_battle("garchomp", "incineroar"), config)
    # Two actives x two spreads each = the full cross product, and nothing is certain.
    assert len(beliefs) == 4
    assert sum(weight for weight, _assignment in beliefs) == pytest.approx(1.0)
    assert beliefs[0][0] == pytest.approx(0.75 * 0.75)
    assert all(weight < 1.0 for weight, _assignment in beliefs)


def test_capping_below_the_cross_product_renormalizes(fixed_spreads) -> None:
    config = PolicyConfig(exact_search_spread_hypotheses=2)
    beliefs = _spread_beliefs(_battle("garchomp", "incineroar"), config)
    assert len(beliefs) == 2
    # Truncation must not leave the surviving branches summing to less than one; a
    # belief-weighted average over weights that sum to 0.75 is not an average.
    assert sum(weight for weight, _assignment in beliefs) == pytest.approx(1.0)


def test_no_active_opponent_yields_one_empty_belief(fixed_spreads) -> None:
    beliefs = _spread_beliefs(_battle(), PolicyConfig())
    assert beliefs == [(1.0, {})]


def test_cap_below_one_is_rejected() -> None:
    with pytest.raises(ValueError, match="at least 1"):
        _spread_beliefs(_battle("garchomp"), PolicyConfig(exact_search_spread_hypotheses=0))


def test_spread_key_separates_beliefs_that_need_a_rebuilt_battle() -> None:
    # rebase() re-patches when the key matches and rebuilds when it does not, so two
    # beliefs differing only in a timer must share a key and two differing in a spread
    # must not.
    spread_a = {"garchomp": ({"atk": 32}, "jolly")}
    spread_b = {"garchomp": ({"hp": 32}, "impish")}
    timer_a = HiddenStateHypothesis(weight=1.0, payload={})
    timer_b = HiddenStateHypothesis(
        weight=1.0, payload={"p2": {"a": {"sleep_remaining": 2}}}
    )
    assert (
        MirrorHypothesis(0.5, spread_a, timer_a).spread_key
        == MirrorHypothesis(0.5, spread_a, timer_b).spread_key
    )
    assert (
        MirrorHypothesis(0.5, spread_a, timer_a).spread_key
        != MirrorHypothesis(0.5, spread_b, timer_a).spread_key
    )


def test_hypothesis_without_timers_has_an_empty_patch_payload() -> None:
    assert MirrorHypothesis(1.0, {}).payload == {}


def test_real_usage_data_makes_the_top_spread_uncertain() -> None:
    # Uses the committed corpus rather than the fixture: the point of the cap existing at
    # all is that the most popular spread is not a safe bet.
    config = PolicyConfig(exact_search_spread_hypotheses=3)
    beliefs = _spread_beliefs(_battle("incineroar"), config)
    if len(beliefs) == 1:  # species missing from the corpus in this checkout
        return
    assert beliefs[0][0] < 1.0
    assert sum(weight for weight, _assignment in beliefs) == pytest.approx(1.0)


# --- beliefs must narrow as the battle reveals things -------------------------------
#
# vgc.opponent_belief already reweights the corpus prior by observed move order and
# damage. These check the mirror consumes that POSTERIOR rather than the flat prior, so
# "they outsped my Pokemon" actually shrinks the hypothesis set the search branches over.


def _battle_with_preview(*species: str) -> SimpleNamespace:
    mons = [SimpleNamespace(species=name, fainted=False, moves={}, item=None,
                            ability=None, status=None, current_hp_fraction=1.0)
            for name in species]
    return SimpleNamespace(
        opponent_active_pokemon=mons,
        teampreview_opponent_team=mons,
        opponent_team={name: mon for name, mon in zip(species, mons, strict=True)},
    )


def _speed_evidence(species_id: str, threshold: float) -> BattleMemory:
    memory = BattleMemory(battle_tag="test")
    memory.speed_observations.append(
        SpeedObservation(
            opponent_species=species_id, threshold=threshold, relation="at_least"
        )
    )
    return memory


def test_observing_that_they_outsped_us_reweights_toward_fast_spreads() -> None:
    config = PolicyConfig(exact_search_spread_hypotheses=3)
    battle = _battle_with_preview("charizard")

    prior = _spread_beliefs(battle, config)
    if len(prior) < 2:
        pytest.skip("charizard has a single corpus spread in this checkout")

    def speed_of(assignment):
        from vgc.stats import calculate_stats

        spread, nature = assignment["charizard"]
        return calculate_stats("charizard", spread, nature)["spe"]

    speeds = sorted(speed_of(assignment) for _weight, assignment in prior)
    # Say we watched it move before something faster than its slowest hypothesis.
    memory = _speed_evidence("charizard", float(speeds[-1]))
    posterior = _spread_beliefs(battle, config, memory)

    prior_top = max(prior, key=lambda row: row[0])
    posterior_top = max(posterior, key=lambda row: row[0])
    # The surviving belief must be one that can actually reach the observed Speed.
    assert speed_of(posterior_top[1]) >= speeds[-1]
    assert posterior_top[0] > prior_top[0]
    assert sum(weight for weight, _assignment in posterior) == pytest.approx(1.0)


def test_contradicted_spreads_are_suppressed_but_not_deleted() -> None:
    # vgc.opponent_belief keeps a mismatch at 5% rather than zero, because speed ties and
    # crits make a single observation noisy. The mirror must not launder that into
    # certainty.
    config = PolicyConfig(exact_search_spread_hypotheses=3)
    battle = _battle_with_preview("charizard")
    prior = _spread_beliefs(battle, config)
    if len(prior) < 2:
        pytest.skip("charizard has a single corpus spread in this checkout")
    memory = _speed_evidence("charizard", 9999.0)  # nothing can be this fast
    posterior = _spread_beliefs(battle, config, memory)
    assert len(posterior) == len(prior)
    assert all(0.0 < weight < 1.0 for weight, _assignment in posterior)


def test_no_memory_falls_back_to_the_flat_prior(fixed_spreads) -> None:
    config = PolicyConfig(exact_search_spread_hypotheses=2)
    battle = _battle("garchomp")
    assert _spread_beliefs(battle, config, None) == _spread_beliefs(battle, config)


def test_combined_hidden_configurations_are_capped_and_renormalized(monkeypatch) -> None:
    config = PolicyConfig(exact_search_total_hypotheses=8)
    mirror = object.__new__(LiveExactMirror)
    mirror.config = config
    mirror.last_hypothesis_audit = {}
    monkeypatch.setattr("vgc.rl.live_mirror.snapshot_battle", lambda _battle, **_kw: object())
    monkeypatch.setattr(
        "vgc.rl.live_mirror.enumerate_hidden_state_hypotheses",
        lambda _state, _config: [
            HiddenStateHypothesis(0.6),
            HiddenStateHypothesis(0.4, {"opponent": {"x": {"sleepTime": 2}}}),
        ],
    )
    monkeypatch.setattr(
        "vgc.rl.live_mirror._spread_beliefs",
        lambda _battle, _config, _memory: [(0.7, {"a": ({"spe": 32}, "jolly")}), (0.3, {})],
    )
    monkeypatch.setattr(
        "vgc.rl.live_mirror._set_beliefs",
        lambda _battle, _config, _memory: [(0.8, {"a": {"moves": ("protect",)}}), (0.2, {})],
    )
    monkeypatch.setattr(
        "vgc.rl.live_mirror._bring_beliefs",
        lambda _battle, _config: [(0.75, ("a", "b", "c", "d")), (0.25, ("a", "b", "c", "e"))],
    )

    hypotheses = mirror.hypotheses(object())

    assert len(hypotheses) == 8
    assert sum(entry.weight for entry in hypotheses) == pytest.approx(1.0)
    assert mirror.last_hypothesis_audit["total_before_cap"] == 16
    assert mirror.last_hypothesis_audit["searched"] == 8
    assert mirror.last_hypothesis_audit["retained_probability_mass"] == pytest.approx(1.0)
    assert 0.0 < mirror.last_hypothesis_audit["direct_representative_mass"] < 1.0
    assert mirror.last_hypothesis_audit["compressed"] is True
    assert "flipping_mass" not in mirror.last_hypothesis_audit
    assert len(mirror.last_excluded_hypotheses) == 8


class _FakeOrder:
    def __init__(self, message: str) -> None:
        self.message = message


def _ranking(*pairs: tuple[str, float]) -> list[ScoredOrder]:
    return [
        ScoredOrder(_FakeOrder(message), score, {"searched": True})
        for message, score in pairs
    ]


def _tagged_hypothesis(weight: float, tag: str) -> MirrorHypothesis:
    return MirrorHypothesis(weight=weight, spreads={tag: ({"spe": 32}, "jolly")})


def test_branch_sensitivity_detects_flips_and_accounts_for_mass() -> None:
    rankings = {
        "rep": _ranking(("protect", 10.0), ("attack", 1.0)),
        "agree": _ranking(("protect", 8.0), ("attack", 2.0)),
        "flip": _ranking(("attack", 9.0), ("protect", 0.0)),
    }

    def rank_fn(hypothesis: MirrorHypothesis) -> list[ScoredOrder]:
        return rankings[next(iter(hypothesis.spreads))]

    representatives = [_tagged_hypothesis(0.55, "rep")]
    no_flip = branch_sensitivity(rank_fn, representatives, [_tagged_hypothesis(0.20, "agree")])
    assert no_flip.excluded_branches_checked == 1
    assert no_flip.flipping_branches == 0
    assert no_flip.flipping_mass == pytest.approx(0.0)

    one_flip = branch_sensitivity(rank_fn, representatives, [_tagged_hypothesis(0.12, "flip")])
    assert one_flip.excluded_branches_checked == 1
    assert one_flip.flipping_branches == 1
    assert one_flip.flipping_mass == pytest.approx(0.12)

    mixed = branch_sensitivity(
        rank_fn,
        representatives,
        [_tagged_hypothesis(0.10, "agree"), _tagged_hypothesis(0.08, "flip")],
    )
    assert mixed.excluded_branches_checked == 2
    assert mixed.flipping_branches == 1
    assert mixed.flipping_mass == pytest.approx(0.08)


_PREVIEW = ["garchomp", "klefki", "incineroar", "sylveon", "torkoal", "farigiraf"]
_OURS = ["charizard", "whimsicott", "basculegion", "kingambit", "rillaboom", "urshifu"]


def _mon(species: str) -> SimpleNamespace:
    return SimpleNamespace(species=species)


def _bring_battle(appeared: tuple[str, ...] = ()) -> SimpleNamespace:
    preview = [_mon(name) for name in _PREVIEW]
    return SimpleNamespace(
        teampreview_opponent_team=preview,
        teampreview_team=[_mon(name) for name in _OURS],
        opponent_team={name: _mon(name) for name in appeared},
    )


def _uncapped() -> PolicyConfig:
    return PolicyConfig(exact_search_bring_hypotheses=15)


def test_bring_beliefs_before_any_reveal_is_a_normalized_preview_distribution() -> None:
    config = PolicyConfig()
    beliefs = _bring_beliefs(_bring_battle(), config)
    weights = [weight for weight, _brought in beliefs]
    subsets = [frozenset(brought) for _weight, brought in beliefs]
    assert 0 < len(beliefs) <= config.exact_search_bring_hypotheses
    assert all(len(brought) == 4 for _weight, brought in beliefs)
    assert all(set(brought).issubset(_PREVIEW) for _weight, brought in beliefs)
    assert len(subsets) == len(set(subsets))
    assert all(weight > 0.0 for weight in weights)
    assert abs(sum(weights) - 1.0) < 1e-9


def test_bring_beliefs_after_two_reveals_keep_only_compatible_subsets() -> None:
    appeared = ("incineroar", "sylveon")
    beliefs = _bring_beliefs(_bring_battle(appeared), _uncapped())
    required = set(appeared)
    compatible = {
        frozenset(combo)
        for combo in itertools.combinations(_PREVIEW, 4)
        if required.issubset(combo)
    }
    assert beliefs
    assert all(required.issubset(brought) for _weight, brought in beliefs)
    assert {frozenset(brought) for _weight, brought in beliefs} == compatible
    assert abs(sum(weight for weight, _brought in beliefs) - 1.0) < 1e-9
    assert all(weight > 0.0 for weight, _brought in beliefs)


def test_bring_beliefs_after_four_reveals_is_certain() -> None:
    appeared = tuple(_PREVIEW[:4])
    beliefs = _bring_beliefs(_bring_battle(appeared), _uncapped())
    assert len(beliefs) == 1
    assert beliefs[0][0] == pytest.approx(1.0)
    assert set(beliefs[0][1]) == set(appeared)


@pytest.mark.parametrize("mode", ["raises", "empty"])
def test_bring_beliefs_falls_back_to_uniform_compatible_combinations(
    monkeypatch, mode: str
) -> None:
    def fake_predict(*_args, **_kwargs):
        if mode == "raises":
            raise ValueError("no preview")
        return []

    monkeypatch.setattr("vgc.preview_predict.predict_preview_hybrid", fake_predict)
    appeared = ("garchomp", "klefki")
    beliefs = _bring_beliefs(_bring_battle(appeared), _uncapped())
    required = set(appeared)
    expected = {
        tuple(combo)
        for combo in itertools.combinations(_PREVIEW, 4)
        if required.issubset(combo)
    }
    brought = [subset for _weight, subset in beliefs]
    assert set(brought) == expected
    assert all(required.issubset(subset) for subset in brought)
    assert all(weight == pytest.approx(1.0 / len(expected)) for weight, _subset in beliefs)
    assert abs(sum(weight for weight, _subset in beliefs) - 1.0) < 1e-9


@pytest.mark.integration
def test_branch_sensitivity_audit_populates_flip_mass_on_a_real_position() -> None:
    if not DEFAULT_SHOWDOWN_REPO.exists():
        pytest.skip("local Pokemon Showdown checkout is unavailable")
    result = run_belief_audit(
        (REPO_ROOT / "teams/meta1.packed.txt").read_text().strip(),
        (REPO_ROOT / "teams/regmb_rain_balance.packed.txt").read_text().strip(),
    )
    audit = result["multi"]["audit"]
    assert "excluded_branches_checked" in audit
    assert "flipping_branches" in audit
    assert 0.0 <= float(audit["flipping_mass"]) <= 1.0
    assert audit["excluded_branches_checked"] == result["excluded_branches_checked"]


def test_live_item_deduction_promotes_scarf_from_speed_and_no_recoil() -> None:
    from vgc.opponent_belief import build_opponent_beliefs

    mem = BattleMemory("deduce-scarf")
    mem.our_role = "p1"
    mem.observe_protocol(
        [
            ["", "switch", "p1a: Froslass", "Froslass, L50, F", "100/100"],
            ["", "switch", "p2a: Regidrago", "Regidrago, L50", "100/100"],
            ["", "turn", "1"],
            ["", "move", "p2a: Regidrago", "Dragon Energy", "p1a: Froslass"],
            ["", "-damage", "p1a: Froslass", "40/100"],
            # Move 2 starts with NO |-damage|...|from item: Life Orb on Regidrago!
            ["", "move", "p1a: Froslass", "Shadow Ball", "p2a: Regidrago"],
            ["", "-damage", "p2a: Regidrago", "60/100"],
            ["", "upkeep"],
            ["", "turn", "2"],
        ]
    )
    # Also Regidrago outsped our 178-Spe Froslass without Tailwind/Trick Room!
    mem.speed_observations.append(SpeedObservation("regidrago", threshold=178.0, relation="at_least"))

    assert "regidrago" in mem.opponent_no_lifeorb_recoil
    assert "regidrago" in mem.opponent_no_leftovers_upkeep

    battle = _battle_with_preview("regidrago")
    bel = build_opponent_beliefs(battle, mem, PolicyConfig())[0]
    assert bel.set_hypotheses[0].item == "choicescarf"
    assert bel.item_probabilities["choicescarf"] > 0.50
    assert bel.item_probabilities["lifeorb"] < 0.05


def test_live_protocol_tracks_multi_move_stint_and_downweights_choice_and_av() -> None:
    from vgc.opponent_belief import _set_hypotheses

    mem = BattleMemory("multi-move")
    mem.our_role = "p1"
    mem.observe_protocol(
        [
            ["", "switch", "p2a: Gholdengo", "Gholdengo, L50", "100/100"],
            ["", "turn", "1"],
            ["", "move", "p2a: Gholdengo", "Make It Rain", "p1a: Froslass"],
            ["", "turn", "2"],
            ["", "move", "p2a: Gholdengo", "Protect", "p2a: Gholdengo"],
            ["", "turn", "3"],
        ]
    )
    assert "gholdengo" in mem.opponent_multi_move_stint

    entry = {
        "appearances": 100,
        "moves": {"makeitrain": 95, "shadowball": 90, "protect": 60, "nastyplot": 50},
        "items": {"choicespecs": 60, "assaultvest": 30, "lifeorb": 10},
        "abilities": {"goodasgold": 100},
        "configurations": [
            {"moves": ["makeitrain", "protect"], "item": "choicespecs", "ability": "goodasgold", "count": 60},
            {"moves": ["makeitrain", "protect"], "item": "assaultvest", "ability": "goodasgold", "count": 30},
            {"moves": ["makeitrain", "nastyplot", "protect", "shadowball"], "item": "lifeorb", "ability": "goodasgold", "count": 10},
        ],
    }
    hyps = _set_hypotheses(
        entry,
        revealed_moves={"makeitrain", "protect"},
        known_item=None,
        known_ability=None,
        species_id="gholdengo",
        memory=mem,
    )
    assert hyps[0].item == "lifeorb"
    assert hyps[0].probability > 0.65


def test_set_hypotheses_keeps_three_distinct_items_without_move_clone_crowding() -> None:
    from vgc.opponent_belief import _set_hypotheses

    entry = {
        "appearances": 1000,
        "moves": {"dragonenergy": 950, "dracometeor": 900, "earthpower": 850, "protect": 700, "dragonpulse": 300, "ancientpower": 120},
        "items": {"lifeorb": 400, "dragonfang": 300, "choicespecs": 300},
        "abilities": {"dragonsmaw": 1000},
        "configurations": [
            {"moves": ["dracometeor", "dragonenergy", "earthpower", "protect"], "item": "lifeorb", "ability": "dragonsmaw", "count": 350},
            {"moves": ["dracometeor", "dragonenergy", "dragonpulse", "earthpower"], "item": "lifeorb", "ability": "dragonsmaw", "count": 200},
            {"moves": ["dracometeor", "dragonenergy", "earthpower", "protect"], "item": "dragonfang", "ability": "dragonsmaw", "count": 180},
            {"moves": ["dracometeor", "dragonenergy", "dragonpulse", "earthpower"], "item": "choicespecs", "ability": "dragonsmaw", "count": 170},
        ],
    }
    hyps = _set_hypotheses(entry, revealed_moves=set(), known_item=None, known_ability=None)
    assert len(hyps) == 3
    assert {h.item for h in hyps} == {"lifeorb", "dragonfang", "choicespecs"}


def test_mega_forme_spreads_and_status_speed_observation() -> None:
    from vgc.battle_memory import TurnMemory
    from vgc.damage import PokemonState
    from vgc.opponent_belief import build_opponent_beliefs

    mem = BattleMemory("mega-status-speed")
    mem.our_role = "p1"
    froslass_state = PokemonState(
        species_id="froslass",
        sp_spread={"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
        nature="timid",
        ability="cursedbody",
        item="froslassite",
    )
    mem.turns.append(
        TurnMemory(
            turn=1,
            our_active=("froslass",),
            opponent_active=("gengar",),
            our_hp={"froslass": 100.0},
            opponent_hp={"gengar": 100.0},
            weather=(),
            our_effective_speed={"froslass": 178.0},
            our_states={"froslass": froslass_state},
        )
    )
    mem.observe_protocol(
        [
            ["", "switch", "p1a: Froslass", "Froslass, L50, F", "100/100"],
            ["", "switch", "p2a: Gengar", "Gengar, L50, M", "100/100"],
            ["", "turn", "1"],
            ["", "detailschange", "p1a: Froslass", "Froslass-Mega, L50, F"],
            ["", "-mega", "p1a: Froslass", "Froslass", "Froslassite"],
            ["", "detailschange", "p2a: Gengar", "Gengar-Mega, L50, M"],
            ["", "-mega", "p2a: Gengar", "Gengar", "Gengarite"],
            # Mega Gengar uses status move Perish Song BEFORE Mega Froslass (189 Spe) moves.
            ["", "move", "p2a: Gengar", "Perish Song", "p2a: Gengar"],
            ["", "move", "p1a: Froslass", "Shadow Ball", "p2a: Gengar"],
            ["", "turn", "2"],
        ]
    )

    assert len(mem.speed_observations) == 1
    obs = mem.speed_observations[0]
    assert obs.opponent_species == "gengar"
    assert obs.relation == "at_least"
    assert obs.threshold == pytest.approx(189.0)
    assert obs.opponent_forme == "gengarmega"

    battle = _battle_with_preview("gengar")
    bel = build_opponent_beliefs(battle, mem, PolicyConfig())[0]
    assert len(bel.hypotheses) <= 3
    # Must NOT fall back to 0-Spe Quiet pre-Mega Gengar spread.
    assert bel.hypotheses[0].nature != "quiet"
    assert bel.hypotheses[0].stats("gengarmega")["spe"] >= 189


def test_prankster_status_move_does_not_record_speed_observation() -> None:
    from vgc.battle_memory import TurnMemory
    from vgc.damage import PokemonState

    mem = BattleMemory("prankster-skip")
    mem.our_role = "p1"
    froslass_state = PokemonState(
        species_id="froslassmega",
        sp_spread={"hp": 2, "atk": 0, "def": 0, "spa": 32, "spd": 0, "spe": 32},
        nature="timid",
        ability="snowwarning",
        item="froslassite",
    )
    mem.turns.append(
        TurnMemory(
            turn=1,
            our_active=("froslass",),
            opponent_active=("whimsicott",),
            our_hp={"froslass": 100.0},
            opponent_hp={"whimsicott": 100.0},
            weather=(),
            our_effective_speed={"froslass": 189.0},
            our_states={"froslass": froslass_state},
        )
    )
    mem.observe_protocol(
        [
            ["", "switch", "p1a: Froslass", "Froslass, L50, F", "100/100"],
            ["", "switch", "p2a: Whimsicott", "Whimsicott, L50, M", "100/100"],
            ["", "turn", "1"],
            ["", "move", "p2a: Whimsicott", "Tailwind", "p2a: Whimsicott"],
            ["", "move", "p1a: Froslass", "Shadow Ball", "p2a: Whimsicott"],
            ["", "turn", "2"],
        ]
    )
    assert mem.speed_observations == []


def test_hypothesized_choice_item_locks_opponent_in_rust_mirror_and_worlds_sorted() -> None:
    import vgc.poke_env_compat  # noqa: F401
    from vgc.rl.rust_search import RustExactMirror

    from poke_env.battle.double_battle import DoubleBattle
    from poke_env.battle.pokemon import Pokemon
    from poke_env.teambuilder.teambuilder import Teambuilder

    packed = (Path(__file__).resolve().parents[1] / "teams/md_ladder_01.packed.txt").read_text().strip()
    battle = DoubleBattle("tag", "laplacestheorems", logging.getLogger("test"), gen=9)
    battle._player_role = "p1"
    for idx, entry in enumerate(Teambuilder.parse_packed_team(packed)):
        sp_name = entry.species or entry.nickname
        mon = Pokemon(gen=9, details=f"{sp_name}, L50")
        mon._active = idx < 2
        battle._team[f"p1a: {idx}"] = mon
    basc = Pokemon(gen=9, details="Basculegion, L50, M")
    basc._active = True
    basc.moved("wavecrash")
    battle._opponent_team["p2a: Basculegion"] = basc
    battle._opponent_active_pokemon = [basc, None]
    battle._active_pokemon = list(battle._team.values())[:2]
    battle._teampreview_opponent_team = [
        basc,
        *[Pokemon(gen=9, details=f"{sp}, L50") for sp in ("Froslass", "Heatran", "Rillaboom", "Staraptor", "Kingambit")],
    ]
    battle._turn = 2
    battle._last_request = {
        "active": [
            {"moves": [{"move": "Blizzard", "id": "blizzard", "pp": 8, "maxpp": 8, "target": "allAdjacentFoes"}]},
            {"moves": [{"move": "Shadow Ball", "id": "shadowball", "pp": 16, "maxpp": 16, "target": "normal"}]},
        ],
        "side": {"pokemon": [{"ident": f"p1a: {i}", "details": e.species or e.nickname, "condition": "100/100", "active": i < 2, "moves": e.moves} for i, e in enumerate(Teambuilder.parse_packed_team(packed))]},
    }

    mem = BattleMemory("choice-lock-hyp")
    mem.our_role = "p1"
    mem.observe_protocol(
        [
            ["", "switch", "p2a: Basculegion", "Basculegion, L50, M", "100/100"],
            ["", "turn", "1"],
            ["", "move", "p2a: Basculegion", "Wave Crash", "p1a: Froslass"],
            ["", "turn", "2"],
        ]
    )
    # Build two worlds: one Choice Scarf, one Focus Sash (non-Choice).
    spread = ({"hp": 2, "atk": 32, "def": 0, "spa": 0, "spd": 0, "spe": 32}, "adamant")
    hyp_scarf = MirrorHypothesis(
        weight=0.7,
        spreads={"basculegion": spread},
        sets={"basculegion": {"item": "choicescarf", "ability": "adaptability", "moves": ["wavecrash", "lastrespects", "aquajet", "flipturn"]}},
        brought=("basculegion",),
    )
    hyp_sash = MirrorHypothesis(
        weight=0.3,
        spreads={"basculegion": spread},
        sets={"basculegion": {"item": "focussash", "ability": "adaptability", "moves": ["wavecrash", "lastrespects", "aquajet", "protect"]}},
        brought=("basculegion",),
    )
    mirror = RustExactMirror(packed, PolicyConfig(exact_search_total_hypotheses=4))
    hyps = mirror.hypotheses(battle, memory=mem, worlds=4)
    assert hyps == sorted(hyps, key=lambda h: float(h.weight), reverse=True)

    root_scarf = mirror.build(battle, hyp_scarf, memory=mem)
    root_sash = mirror.build(battle, hyp_sash, memory=mem)
    scarf_moves = {str(c).split(",")[0].strip() for c in root_scarf.battle.legal_choices(root_scarf.opp_side_idx)}
    sash_moves = {str(c).split(",")[0].strip() for c in root_sash.battle.legal_choices(root_sash.opp_side_idx)}
    scarf_move_slots = {m.split()[1] for m in scarf_moves if m.startswith("move ")}
    sash_move_slots = {m.split()[1] for m in sash_moves if m.startswith("move ")}
    # Choice Scarf locks Basculegion into the single move it just used; Sash keeps all 4 unlocked.
    assert len(scarf_move_slots) == 1
    assert len(sash_move_slots) >= 3


def test_rank_for_side_preserves_slot1_diversity_under_crowding() -> None:
    import asyncio
    import json
    from vgc.battle_state_replay import _feed_messages, _replay_player, messages_through_decision_cutoff
    from vgc.rl.rust_policy import load_rust_policy
    from vgc.rl.rust_search import search_public_rust

    ckpt = Path(__file__).resolve().parents[1] / "runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt"
    replay = Path(__file__).resolve().parents[1] / "runs/ladder.jsonl"
    if not ckpt.exists() or not replay.exists():
        pytest.skip("checkpoint or ladder replay unavailable")
    rows = [json.loads(ln) for ln in replay.read_text().splitlines() if ln.strip()]
    g19 = next((r for r in rows if r.get("session_id") == "20261209T060948Z" and str(r.get("battle_tag", "")).endswith("2726473604")), None)
    if g19 is None or not Path(g19["state_replay_path"]).exists():
        pytest.skip("G19 state_replay unavailable")
    bundle = json.loads(Path(g19["state_replay_path"]).read_text())
    di = next(i for i, d in enumerate(bundle["decisions"]) if d["phase"] == "move" and d["turn"] == 5)

    async def _run():
        player, tag = _replay_player(bundle)
        battle = await _feed_messages(player, tag, messages_through_decision_cutoff(bundle, di))
        policy = load_rust_policy(ckpt)
        res, _ = search_public_rust(
            battle, bundle["own_packed_team"], policy, worlds=4, actions=8, seeds=2, iterations=400, seed=1, memory=player._memory_for(battle)
        )
        slot1_plans = {a.split(",")[1].strip() for a in res.actions if "," in a}
        assert len(slot1_plans) >= 2

    asyncio.run(_run())


def test_rust_search_aborts_immediately_when_clock_cancelled(monkeypatch: pytest.MonkeyPatch) -> None:
    import contextvars
    import threading
    import time

    pikapro = pytest.importorskip("pikapro")
    assert pikapro is not None
    from vgc.clock import bind_cancel
    from vgc.rl.env import DirectBattle
    from vgc.rl.rust_policy import RustFactoredPolicy
    import vgc.rl.rust_search as rs
    from vgc.rl.replica_engine import ReplicaRustWorker

    team = (REPO_ROOT / "teams/md_ladder_01.packed.txt").read_text().strip()
    policy = RustFactoredPolicy(width=32, layers=1).eval()

    def _forbid_rollout(*_args, **_kwargs):
        raise AssertionError("GPU rollout should not execute when clock is already cancelled")

    monkeypatch.setattr(rs, "_batch_step_policy_rollout", _forbid_rollout)

    with ReplicaRustWorker() as worker:
        live = DirectBattle.start(worker, "cancel-test", team, team, seed=[1, 2, 3, 4])
        try:
            live.step({"p1": "team 1234", "p2": "team 1234"})
            battle = live.battles["p1"]
            sentinel = object()
            battle._vgc_direct_root = sentinel
            mirror = rs.RustExactMirror(team)
            cancel_event = threading.Event()
            cancel_event.set()

            def _run():
                bind_cancel(cancel_event)
                t0 = time.monotonic()
                res, audit = rs.search_public_rust(
                    battle, team, policy, worlds=4, actions=4, seeds=2, iterations=200, mirror=mirror
                )
                return res, audit, time.monotonic() - t0

            res, audit, elapsed = contextvars.copy_context().run(_run)
            assert elapsed < 0.5
            assert audit.get("cancelled") is True
            assert len(res.actions) >= 1
            assert vars(battle).get("_vgc_direct_root") is sentinel
        finally:
            live.close()


def test_rust_search_trims_optional_rollouts_under_tight_deadline(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    import contextvars
    import time

    pikapro = pytest.importorskip("pikapro")
    assert pikapro is not None
    from vgc.clock import bind_deadline
    from vgc.rl.env import DirectBattle
    from vgc.rl.rust_policy import RustFactoredPolicy
    import vgc.rl.rust_search as rs
    from vgc.rl.replica_engine import ReplicaRustWorker

    team = (REPO_ROOT / "teams/md_ladder_01.packed.txt").read_text().strip()
    policy = RustFactoredPolicy(width=32, layers=1).eval()
    rollout_calls = 0

    def _count_rollout(*_args, **_kwargs):
        nonlocal rollout_calls
        rollout_calls += 1

    monkeypatch.setattr(rs, "_batch_step_policy_rollout", _count_rollout)

    with ReplicaRustWorker() as worker:
        live = DirectBattle.start(worker, "deadline-trim-test", team, team, seed=[5, 6, 7, 8])
        try:
            live.step({"p1": "team 1234", "p2": "team 1234"})
            battle = live.battles["p1"]
            mirror = rs.RustExactMirror(team)

            def _run():
                bind_deadline(time.monotonic() + 1.5)
                return rs.search_public_rust(
                    battle, team, policy, worlds=8, actions=4, seeds=4, iterations=400, mirror=mirror
                )

            res, audit = contextvars.copy_context().run(_run)
            assert audit.get("budget_trimmed") is True
            assert audit.get("cancelled") is not True
            assert rollout_calls == 0
            assert len(res.actions) >= 1
            assert sum(res.probabilities) == pytest.approx(1.0, abs=1e-5)
        finally:
            live.close()


def test_set_beliefs_penalizes_multi_mega_and_post_mega_stone_worlds() -> None:
    import vgc.poke_env_compat  # noqa: F401
    from poke_env.battle.double_battle import DoubleBattle
    from poke_env.battle.pokemon import Pokemon
    from vgc.rl.live_mirror import _set_beliefs

    battle = DoubleBattle("mega-coherence", "laplacestheorems", logging.getLogger("test"), gen=9)
    battle._player_role = "p1"
    glim = Pokemon(gen=9, details="Glimmora, L50, F")
    glim._active = True
    meta = Pokemon(gen=9, details="Metagross, L50")
    meta._active = True
    battle._opponent_team = {"p2a: Glimmora": glim, "p2b: Metagross": meta}
    battle._opponent_active_pokemon = {"p2a": glim, "p2b": meta}
    battle._teampreview_opponent_team = [
        glim,
        meta,
        *[Pokemon(gen=9, details=f"{sp}, L50") for sp in ("Kingambit", "Garchomp", "Primarina", "Sneasler")],
    ]
    battle._turn = 1

    mem = BattleMemory("mega-coherence", our_role="p1")
    mem.observe_protocol(
        [
            ["", "switch", "p2a: Glimmora", "Glimmora, L50, F", "100/100"],
            ["", "switch", "p2b: Metagross", "Metagross, L50", "100/100"],
            ["", "turn", "1"],
        ]
    )
    cfg = PolicyConfig(exact_search_set_hypotheses=6)
    pre_worlds = _set_beliefs(battle, cfg, mem)
    single_mega_weights = [
        w
        for w, sets in pre_worlds
        if ((sets["glimmora"]["item"] == "glimmoranite") != (sets["metagross"]["item"] == "metagrossite"))
    ]
    double_mega_weights = [
        w
        for w, sets in pre_worlds
        if sets["glimmora"]["item"] == "glimmoranite" and sets["metagross"]["item"] == "metagrossite"
    ]
    assert single_mega_weights
    assert max(single_mega_weights) > (max(double_mega_weights) if double_mega_weights else 0.0)

    # Once Metagross Mega Evolves, Glimmora cannot hold an active unrevealed Mega Stone over non-Mega items.
    mem.observe_protocol(
        [
            ["", "-mega", "p2b: Metagross", "Metagross", "Metagrossite"],
            ["", "detailschange", "p2b: Metagross", "Metagross-Mega, L50"],
        ]
    )
    post_worlds = _set_beliefs(battle, cfg, mem)
    assert post_worlds[0][1]["glimmora"]["item"] != "glimmoranite"


def test_select_search_action_index_deterministic_above_60_and_mixes_close_lines() -> None:
    import numpy as np
    from vgc.rl.replica_search import ReplicaSearchResult
    from vgc.rl.rust_search import select_search_action_index

    res_clear = ReplicaSearchResult(
        actions=("move 2 1 mega, move 2 2", "move 1 mega, move 2 2", "switch 4, move 2 2"),
        probabilities=(0.647, 0.352, 0.001),
        value=0.5,
        opponent_probabilities=((1.0,),),
        opponent_actions=(("<wait>",),),
        exploitability=0.0,
    )
    picks_clear = {
        select_search_action_index(res_clear, np.random.default_rng(seed))
        for seed in range(50)
    }
    assert picks_clear == {0}

    res_close = ReplicaSearchResult(
        actions=("move 4, move 2 1", "move 1 mega, move 2 1"),
        probabilities=(0.55, 0.45),
        value=0.2,
        opponent_probabilities=((1.0,),),
        opponent_actions=(("<wait>",),),
        exploitability=0.0,
    )
    picks_close = {
        select_search_action_index(res_close, np.random.default_rng(seed))
        for seed in range(50)
    }
    assert picks_close == {0, 1}


def test_opponent_rank_for_side_preserves_slot_diversity() -> None:
    import asyncio
    import json
    from vgc.battle_state_replay import messages_through_decision_cutoff, replay_battle_at_cutoff
    from vgc.rl.rust_policy import load_rust_policy
    from vgc.rl.rust_search import search_public_rust

    ckpt = REPO_ROOT / "runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt"
    sr_path = REPO_ROOT / "runs/ladder/state-replays/battle-gen9championsvgc2026regmd-2726798024.json"
    if not ckpt.exists() or not sr_path.exists():
        pytest.skip("checkpoint or G16 state_replay unavailable")
    bundle = json.loads(sr_path.read_text())
    di = next(i for i, d in enumerate(bundle["decisions"]) if d["phase"] == "move" and d["turn"] == 2)

    async def _run():
        battle = await replay_battle_at_cutoff(bundle, di)
        mem = BattleMemory(bundle["battle_tag"], our_role=bundle["player_side"])
        for msg in messages_through_decision_cutoff(bundle, di):
            mem.observe_protocol(msg)
        policy = load_rust_policy(ckpt, device="cpu")
        res, _ = search_public_rust(
            battle,
            bundle["own_packed_team"],
            policy,
            worlds=4,
            actions=8,
            seeds=2,
            iterations=400,
            seed=1,
            memory=mem,
        )
        opp_slot0_plans = {a.split(",")[0].strip() for a in res.opponent_actions[0] if "," in a}
        assert len(opp_slot0_plans) >= 2

    asyncio.run(_run())


_TEAMMATES = ("garchomp", "whimsicott", "sinistcha", "sylveon", "rillaboom", "farigiraf")


def _foe_ability(foe: Pokemon, *, seen: bool) -> str:
    """The ability a mirror board gives ``foe``, which has no set belief."""
    others = [name for name in _TEAMMATES if name != foe.species][:5]
    battle = SimpleNamespace(
        opponent_active_pokemon=[],
        opponent_team={"p2: foe": foe} if seen else {},
        teampreview_opponent_team=[foe, *(Pokemon(gen=9, species=name) for name in others)],
    )
    return next(
        to_id(row["ability"])
        for row in _opponent_sets(battle, PolicyConfig())
        if to_id(row["species"]) == foe.species
    )


def test_unseen_foes_get_the_ability_people_use() -> None:
    """The order a species lists its abilities in must not decide what its board gets."""
    differs = 0
    for species_id, prior in set_priors_for(PolicyConfig())["species"].items():
        entry = load_species().get(species_id) or {}
        listed = [to_id(name) for name in (entry.get("abilities") or {}).values()]
        seen = {a: n for a, n in (prior.get("abilities") or {}).items() if a in listed}
        if not seen or entry.get("isMega") or entry.get("baseSpecies", species_id) != entry.get(
            "name", species_id
        ):
            continue
        ability = _foe_ability(Pokemon(gen=9, species=species_id), seen=False)
        assert seen.get(ability) == max(seen.values()), (species_id, ability, seen)
        differs += ability != listed[0]
    assert differs >= 20  # otherwise this would pass without the rule


def test_a_revealed_ability_beats_the_usual_one() -> None:
    foe = Pokemon(gen=9, species="incineroar")
    assert _foe_ability(foe, seen=True) == "intimidate"
    foe.ability = "blaze"
    assert _foe_ability(foe, seen=True) == "blaze"
