"""High-impact public boundary and paired continuation checks for the midgame study."""

import numpy as np
import torch

from offline.v5_midgame import raw_first, root_schedule
from offline.v5_midgame_continue import continue_cases
from offline.v5_midgame_search import MODES, forecast, reserve_switch, run_search
from offline.v5_opening_study import TEAM
from selfplay.v5_teacher_data import PublicGame, SearchBudget
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v5_live import V5LivePolicy


def test_schedule_balances_each_turn_across_seats():
    rows = root_schedule([("one", 1), ("two", 1)], 2, [2, 3, 4, 5], 19)
    for turn in (2, 3, 4, 5):
        assert sorted(r["side"] for r in rows if r["target_turn"] == turn) == [0, 1]


def test_reserve_preserves_budget_and_reserves_only_missing_switch():
    move = ("move", "foo", 0, False)
    switch = ("switch", "bar")
    signatures = {"a": (move, move), "b": (move, move), "c": (switch, move), "d": (move, switch)}
    assert reserve_switch(["a", "b"], list(signatures), signatures, {0: 0.4, 1: 0.5}) == ["a", "d"]
    assert reserve_switch(["a", "c"], list(signatures), signatures, {0: 0.4}) == ["a", "c"]


def test_midgame_forecast_and_search_ignore_unrevealed_opponent_move():
    torch.manual_seed(17)
    model = V5LivePolicy(
        CampaignPolicy(RustFactoredPolicy(width=64, layers=2), "v5").eval(), arm_label="C"
    )
    team = TEAM.read_text().strip()
    variant = team.replace(
        "HyperVoice,DracoMeteor,Tailwind,Protect", "HyperVoice,DracoMeteor,Tailwind,Substitute"
    )
    assert team != variant
    budget = SearchBudget(worlds=2, actions=8, seeds=1, iterations=20, rollout_turns=0)
    fit = dict(
        model=(np.zeros(17), np.ones(17), np.arange(18) * 0.01),
        frozen_cutoff=0.2,
        public_cutoff=0.2,
    )
    with ReplicaRustWorker() as worker:
        games = [
            PublicGame(worker, f"midgame-leak-{i}", [team, opp], [1, 2, 3, 4], budget)
            for i, opp in enumerate((team, variant))
        ]
        for game in games:
            game.step({0: "team 1234", 1: "team 1234"})
            game.step({0: "move 4, move 3", 1: "move 4, move 3"})
            assert game.battle.turn == 2
        assert not np.array_equal(games[0].battle.encode_rich(1), games[1].battle.encode_rich(1))
        np.testing.assert_array_equal(games[0].observation(0)[0], games[1].observation(0)[0])
        forecasts = [forecast(g, 0, model, fit) for g in games]
        assert forecasts[0] == forecasts[1]
        baseline = [run_search(g, 0, model, 45, raw_first(g, 0, model)) for g in games]
        assert baseline[0] == baseline[1]
        for mode in MODES[1:]:
            variants = [
                run_search(
                    g, 0, model, 45, raw_first(g, 0, model), baseline=b, mode=mode, predictions=p
                )
                for g, b, p in zip(games, baseline, forecasts, strict=True)
            ]
            assert variants[0] == variants[1]
        # A separate continuation test reverses candidate order. Matching random
        # streams must reproduce the same outcomes and opponent response.
        root = games[0].battle.fork()
        candidates = list(dict.fromkeys(w for w in baseline[0]["mapped_actions"] if w is not None))[
            :3
        ]
        assert len(candidates) >= 2
        for game in games:
            game.close()
    a = continue_cases(model, [(root, 0, candidates)], 2, 66, batch=2)
    b = continue_cases(model, [(root, 0, list(reversed(candidates)))], 2, 66, batch=2)
    np.testing.assert_array_equal(a[0][0], b[0][0][:, ::-1])
    assert a[1] == b[1]
    np.testing.assert_array_equal(a[2], b[2])
    np.testing.assert_array_equal(a[3], b[3])


def test_prior_adjustment_matches_single_supported_switch_marginal():
    from offline.v5_midgame_priors import adjusted_prior

    move = ("move", "foo", 0, False)
    switch = ("switch", "bar")
    world = dict(
        columns=["a", "b"], priors=[0.9, 0.1], signatures={"a": (move, move), "b": (switch, move)}
    )
    weights = adjusted_prior(world, {"0": {"public": 0.25}}, "public")
    np.testing.assert_allclose(weights, [0.75, 0.25])
    # An unrepresented switch class cannot invent a legal candidate or extra column.
    assert adjusted_prior(world, {"1": {"public": 0.9}}, "public") == world["priors"]
