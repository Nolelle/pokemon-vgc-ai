"""Unit tests for the Phase 3 set-priors feature: `tools/build_set_priors.py`'s
aggregation over parsed replay records, and `vgc.sets.opponent_move_ids`/
`load_set_priors` (the consumer side). One evaluator-level test confirms
`build_context` actually fills `opp_protect_prob` from priors when Open Team Sheets
hasn't revealed a slot's moves.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any

from poke_env.battle.pokemon import Pokemon

import vgc.evaluator as evaluator_module
from vgc.evaluator import build_context
from vgc.models import PolicyConfig
from vgc.sets import load_set_priors, opponent_move_ids
from tools.build_set_priors import (
    _aggregate_replay,
    _build_global_item_category_counts,
    _estimate_true_counts_ht_bayes,
    _rebalance_configurations,
)

# --- tools/build_set_priors.py: aggregation over synthetic parsed records ------------


def _record(
    player: str,
    decision_kind: str,
    active: list[dict | None],
    action: dict | None = None,
    bench: list[dict] | None = None,
) -> dict:
    return {
        "player": player,
        "decision_kind": decision_kind,
        "state": {"our": {"active": active, "bench": bench or []}},
        "action": action or {},
    }


def _new_aggregators() -> tuple[dict, dict, dict, Counter]:
    return defaultdict(Counter), defaultdict(Counter), defaultdict(Counter), Counter()


def test_aggregate_replay_counts_moves_items_abilities_and_appearances() -> None:
    move_counts, item_counts, ability_counts, appearance_counts = _new_aggregators()
    active = [
        {"species": "garchomp", "item": "lifeorb", "ability": "roughskin"},
        {"species": "klefki", "item": None, "ability": "prankster"},
    ]
    records = [
        _record(
            "p1",
            "turn",
            active=active,
            action={
                "slot0": {"kind": "move", "move_id": "earthquake"},
                "slot1": {"kind": "move", "move_id": "protect"},
            },
        )
    ]

    _aggregate_replay(records, move_counts, item_counts, ability_counts, appearance_counts)

    assert appearance_counts["garchomp"] == 1
    assert appearance_counts["klefki"] == 1
    assert move_counts["garchomp"]["earthquake"] == 1
    assert move_counts["klefki"]["protect"] == 1
    assert item_counts["garchomp"]["lifeorb"] == 1
    assert ability_counts["klefki"]["prankster"] == 1


def test_aggregate_replay_dedups_repeated_move_within_one_game() -> None:
    move_counts, item_counts, ability_counts, appearance_counts = _new_aggregators()
    active = [{"species": "garchomp", "item": None, "ability": None}, None]
    records = [
        _record(
            "p1", "turn", active=active, action={"slot0": {"kind": "move", "move_id": "earthquake"}}
        ),
        _record(
            "p1", "turn", active=active, action={"slot0": {"kind": "move", "move_id": "earthquake"}}
        ),
        _record(
            "p1", "turn", active=active, action={"slot0": {"kind": "move", "move_id": "earthquake"}}
        ),
    ]

    _aggregate_replay(records, move_counts, item_counts, ability_counts, appearance_counts)

    # Used the SAME move 3 times in one game -- counted once, not three times, and the
    # species only appeared in one (replay, player), so appearances is 1 too.
    assert move_counts["garchomp"]["earthquake"] == 1
    assert appearance_counts["garchomp"] == 1


def test_aggregate_replay_bench_species_counts_as_appearance_without_moves() -> None:
    move_counts, item_counts, ability_counts, appearance_counts = _new_aggregators()
    records = [
        _record(
            "p1",
            "turn",
            active=[{"species": "garchomp", "item": None, "ability": None}, None],
            bench=[{"species": "klefki", "hp_fraction": 1.0}],
            action={"slot0": {"kind": "move", "move_id": "earthquake"}, "slot1": {"kind": "pass"}},
        )
    ]

    _aggregate_replay(records, move_counts, item_counts, ability_counts, appearance_counts)

    assert appearance_counts["klefki"] == 1
    assert "klefki" not in move_counts


def test_aggregate_replay_item_takes_last_revealed_value_per_game() -> None:
    move_counts, item_counts, ability_counts, appearance_counts = _new_aggregators()
    records = [
        _record(
            "p1",
            "turn",
            active=[{"species": "garchomp", "item": "lifeorb", "ability": None}, None],
            action={"slot0": {"kind": "move", "move_id": "dragonclaw"}},
        ),
        _record(
            "p1",
            "turn",
            active=[{"species": "garchomp", "item": "whiteherb", "ability": None}, None],
            action={"slot0": {"kind": "pass"}},
        ),
    ]

    _aggregate_replay(records, move_counts, item_counts, ability_counts, appearance_counts)

    assert item_counts["garchomp"]["whiteherb"] == 1
    assert "lifeorb" not in item_counts["garchomp"]


def test_aggregate_replay_tracks_players_independently() -> None:
    move_counts, item_counts, ability_counts, appearance_counts = _new_aggregators()
    records = [
        _record(
            "p1",
            "turn",
            active=[{"species": "garchomp", "item": None, "ability": None}, None],
            action={"slot0": {"kind": "move", "move_id": "earthquake"}},
        ),
        _record(
            "p2",
            "turn",
            active=[{"species": "garchomp", "item": None, "ability": None}, None],
            action={"slot0": {"kind": "move", "move_id": "dragonclaw"}},
        ),
    ]

    _aggregate_replay(records, move_counts, item_counts, ability_counts, appearance_counts)

    assert appearance_counts["garchomp"] == 2  # both p1 and p2 ran it this "replay"
    assert move_counts["garchomp"]["earthquake"] == 1
    assert move_counts["garchomp"]["dragonclaw"] == 1


# --- vgc.sets.load_set_priors / opponent_move_ids ------------------------------------


@dataclass
class _FakeMovesPokemon:
    species: str
    moves: dict[str, Any] = field(default_factory=dict)


def test_load_set_priors_missing_file_returns_empty_dict() -> None:
    load_set_priors.cache_clear()
    assert load_set_priors("/nonexistent/path/set_priors.json") == {}


def test_opponent_move_ids_no_fill_when_four_revealed() -> None:
    fake = _FakeMovesPokemon(
        species="garchomp",
        moves={"earthquake": None, "dragonclaw": None, "ironhead": None, "protect": None},
    )
    priors = {"species": {"garchomp": {"appearances": 100, "moves": {"swordsdance": 90}}}}

    result = opponent_move_ids(fake, priors=priors, config=PolicyConfig())

    assert set(result) == {"earthquake", "dragonclaw", "ironhead", "protect"}
    assert "swordsdance" not in result


def test_opponent_move_ids_fill_ordered_by_frequency() -> None:
    fake = _FakeMovesPokemon(species="garchomp", moves={"earthquake": None})
    priors = {
        "species": {
            "garchomp": {
                "appearances": 100,
                "moves": {"protect": 90, "ironhead": 80, "dragonclaw": 70, "swordsdance": 5},
            }
        }
    }

    result = opponent_move_ids(fake, priors=priors, config=PolicyConfig())

    assert result == ["earthquake", "protect", "ironhead", "dragonclaw"]


def test_opponent_move_ids_dedups_revealed_moves_from_fill() -> None:
    fake = _FakeMovesPokemon(species="garchomp", moves={"earthquake": None, "protect": None})
    priors = {
        "species": {
            "garchomp": {
                "appearances": 100,
                "moves": {"protect": 90, "ironhead": 80, "dragonclaw": 70},
            }
        }
    }

    result = opponent_move_ids(fake, priors=priors, config=PolicyConfig())

    assert result == ["earthquake", "protect", "ironhead", "dragonclaw"]
    assert result.count("protect") == 1


def test_opponent_move_ids_min_games_threshold_respected() -> None:
    fake = _FakeMovesPokemon(species="garchomp", moves={"earthquake": None})
    priors = {"species": {"garchomp": {"appearances": 2, "moves": {"protect": 2}}}}
    config = PolicyConfig(set_prior_min_games=5, set_prior_learnset_fallback=False)

    result = opponent_move_ids(fake, priors=priors, config=config)

    assert result == ["earthquake"]


def test_opponent_move_ids_missing_species_is_revealed_only() -> None:
    fake = _FakeMovesPokemon(species="mewtwo", moves={"psychic": None})
    priors = {"species": {"garchomp": {"appearances": 100, "moves": {"protect": 90}}}}

    legacy = PolicyConfig(set_prior_learnset_fallback=False)
    assert opponent_move_ids(fake, priors=priors, config=legacy) == ["psychic"]

    # With the learnset STAB fallback on, revealed moves stay first (Mewtwo's only
    # fallback pick is Psychic, already revealed, so nothing is added or duplicated).
    enabled = PolicyConfig(set_prior_learnset_fallback=True)
    assert opponent_move_ids(fake, priors=priors, config=enabled) == ["psychic"]


def test_opponent_move_ids_empty_priors_is_revealed_only() -> None:
    fake = _FakeMovesPokemon(species="garchomp", moves={"earthquake": None})

    config = PolicyConfig(set_prior_learnset_fallback=False)
    result = opponent_move_ids(fake, priors={}, config=config)

    assert result == ["earthquake"]


def test_opponent_move_ids_disabled_via_config() -> None:
    fake = _FakeMovesPokemon(species="garchomp", moves={"earthquake": None})
    priors = {"species": {"garchomp": {"appearances": 100, "moves": {"protect": 90}}}}
    config = PolicyConfig(use_set_priors=False)

    result = opponent_move_ids(fake, priors=priors, config=config)

    assert result == ["earthquake"]


# --- evaluator-level: build_context fills opp_protect_prob from priors --------------


def test_build_context_fills_protect_probability_from_priors_when_unrevealed(monkeypatch) -> None:
    our_mon = Pokemon(gen=9, species="garchomp")
    opp_mon = Pokemon(gen=9, species="klefki")
    assert opp_mon.moves == {}  # NO revealed moves -- exactly the scenario under test

    fake_battle = SimpleNamespace(
        teampreview_opponent_team=None,
        opponent_team={},
        fields={},
        weather={},
        side_conditions=[],
        opponent_side_conditions=[],
        active_pokemon=[our_mon, None],
        opponent_active_pokemon=[opp_mon, None],
    )
    fake_priors = {
        "species": {"klefki": {"appearances": 50, "moves": {"protect": 45, "spikyshield": 2}}}
    }
    monkeypatch.setattr(evaluator_module, "set_priors_for", lambda config: fake_priors)

    ctx = build_context(fake_battle, PolicyConfig())

    assert ctx.opp_protect_prob[0] > 0.0


def test_aggregate_replay_captures_consumed_enditem_from_raw_log() -> None:
    move_counts, item_counts, ability_counts, appearance_counts = _new_aggregators()
    active = [
        {"species": "pelipper", "item": None, "ability": "drizzle"},
        {"species": "sneasler", "item": None, "ability": "unburden"},
    ]
    records = [
        _record(
            "p1",
            "turn",
            active=active,
            action={
                "slot0": {"kind": "move", "move_id": "weatherball"},
                "slot1": {"kind": "move", "move_id": "closecombat"},
            },
        )
    ]
    raw_log = "\n".join(
        [
            "|switch|p1a: Pelipper|Pelipper, L50, M|100/100",
            "|switch|p1b: Sneasler|Sneasler, L50, M|100/100",
            "|turn|1",
            "|-enditem|p1a: Pelipper|Sitrus Berry|[eat]",
            "|-enditem|p1b: Sneasler|White Herb",
        ]
    )

    _aggregate_replay(
        records,
        move_counts,
        item_counts,
        ability_counts,
        appearance_counts,
        raw_log=raw_log,
    )

    assert item_counts["pelipper"]["sitrusberry"] == 1
    assert item_counts["sneasler"]["whiteherb"] == 1


def test_set_hypotheses_deduplicates_move_order_clones_and_diversifies() -> None:
    from vgc.opponent_belief import _set_hypotheses

    entry = {
        "appearances": 1000,
        "moves": {
            "electroshot": 900,
            "dragonpulse": 800,
            "protect": 850,
            "snarl": 500,
            "flashcannon": 400,
            "aurasphere": 150,
            "dracometeor": 90,
        },
        "items": {"leftovers": 850, "sitrusberry": 150},
        "abilities": {"stamina": 950, "sturdy": 50},
        # Partial configs that previously padded into identical 4-move sets in different orders.
        "configurations": [
            {"moves": ["dragonpulse", "electroshot", "protect"], "item": "leftovers", "ability": "stamina", "count": 400},
            {"moves": ["electroshot", "protect"], "item": "leftovers", "ability": "stamina", "count": 300},
            {"moves": ["dragonpulse", "protect"], "item": "leftovers", "ability": "stamina", "count": 200},
        ],
    }

    hyps = _set_hypotheses(
        entry,
        revealed_moves={"electroshot", "dragonpulse"},
        known_item=None,
        known_ability="stamina",
    )

    assert len(hyps) == 3
    # No duplicate canonical (moves, item, ability) tuples!
    keys = [(tuple(sorted(h.moves)), h.item, h.ability) for h in hyps]
    assert len(set(keys)) == 3
    # Every hypothesis preserves revealed moves and known ability, and includes diversity.
    for h in hyps:
        assert {"electroshot", "dragonpulse"}.issubset(set(h.moves))
        assert h.ability == "stamina"
    all_moves = set().union(*(h.moves for h in hyps))
    assert "dracometeor" in all_moves or "flashcannon" in all_moves
    assert any(h.item == "sitrusberry" for h in hyps)


def test_ht_bayes_observation_model_debiases_loud_items() -> None:
    # 1,000 closed-sheet appearances revealing 350 Life Orbs (76% reveal rate -> ~46% true
    # share) vs silent Choice Specs (1% reveal rate) should let unbiased OTS + Bayes fill
    # silent Choice Specs cleanly without letting loud Life Orb logs drown it out.
    merged = _estimate_true_counts_ht_bayes(
        1000,
        Counter({"lifeorb": 350, "dragonfang": 2}),
        Counter({"lifeorb": 12, "choicespecs": 10}),
        {"lifeorb": 0.85, "choicescarf": 0.15},
        obs_rates={"lifeorb": 0.76, "choicespecs": 0.01, "dragonfang": 0.02},
        chaos_prior_strength=1.5,
    )
    total = sum(merged.values())
    assert merged["choicespecs"] / total >= 0.35
    assert merged["lifeorb"] / total <= 0.55


def test_rebalance_configurations_empirical_naive_bayes_imputes_silent_items() -> None:
    from vgc.data import load_moves
    from vgc.opponent_belief import _set_hypotheses

    moves_db = load_moves()
    # Learn empirical P(move category | item) purely from OTS configs (no hardcoded rules).
    ots_pool = {
        "rillaboom": Counter(
            {
                (("fakeout", "grassyglide", "highhorsepower", "woodhammer"), "assaultvest", "grassysurge"): 30,
            }
        ),
        "gholdengo": Counter(
            {
                (("makeitrain", "nastyplot", "protect", "shadowball"), "lifeorb", "goodasgold"): 12,
                (("makeitrain", "powergem", "shadowball", "thunderbolt"), "choicespecs", "goodasgold"): 12,
            }
        ),
    }
    global_cats = _build_global_item_category_counts(ots_pool, moves_db)
    replay_configs: Counter[tuple[tuple[str, ...], str, str]] = Counter(
        {
            (("makeitrain", "nastyplot", "protect", "shadowball"), "lifeorb", "goodasgold"): 400,
            (("makeitrain", "nastyplot", "protect", "shadowball"), "", "goodasgold"): 300,
            (("makeitrain", "powergem", "shadowball", "thunderbolt"), "", "goodasgold"): 300,
        }
    )
    merged_items = {"lifeorb": 550, "choicespecs": 400, "choicescarf": 50}

    rebalanced = _rebalance_configurations(
        replay_configs,
        ots_pool["gholdengo"],
        merged_items,
        1000,
        moves_db,
        global_item_cat_counts=global_cats,
    )

    assert all(item_id != "" for _mv, item_id, _ab in rebalanced)
    # Empirical Bayes routes the Status-move set overwhelmingly to Life Orb, not Choice Specs.
    specs_status_cnt = sum(
        cnt
        for (mv, it, _ab), cnt in rebalanced.items()
        if it == "choicespecs" and ("protect" in mv or "nastyplot" in mv)
    )
    specs_total = sum(cnt for (_mv, it, _ab), cnt in rebalanced.items() if it == "choicespecs")
    assert 395 <= specs_total <= 405
    assert specs_status_cnt == 0

    entry = {
        "appearances": 1000,
        "moves": {"makeitrain": 950, "shadowball": 900, "protect": 600, "nastyplot": 500, "powergem": 200, "thunderbolt": 200},
        "items": merged_items,
        "abilities": {"goodasgold": 1000},
        "configurations": [
            {"moves": list(mv), "item": it, "ability": ab, "count": cnt}
            for (mv, it, ab), cnt in rebalanced.most_common()
        ],
    }
    hyps = _set_hypotheses(entry, revealed_moves=set(), known_item=None, known_ability=None)
    specs_prob = sum(h.probability for h in hyps if h.item == "choicespecs")
    assert specs_prob >= 0.30
