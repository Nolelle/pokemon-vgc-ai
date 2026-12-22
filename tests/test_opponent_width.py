"""Opponent-only width does not expand own choices or change the public root."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vgc.rl import rust_search
from vgc.rl.replica_search import SampledWorld, search_sampled_worlds


def test_opponent_solver_has_independent_column_cap():
    ours = list(range(8))
    theirs = list(range(24))
    payoffs = np.zeros((8, 24))
    payoffs[0] = 1.0
    result = search_sampled_worlds(
        ours,
        [SampledWorld(payoffs, theirs)],
        lambda obs: obs,
        lambda state, rows, cols: state[: len(rows), : len(cols)],
        action_key=str,
        max_actions=8,
        max_opponent_actions=24,
        iterations=100,
    )
    assert result.actions == tuple(ours)
    assert result.opponent_actions == (tuple(theirs),)
    assert result.probabilities[0] > 0.99 - 0.01
    with pytest.raises(ValueError, match="opponent action limit"):
        search_sampled_worlds(
            ours,
            [SampledWorld(payoffs, theirs)],
            lambda obs: obs,
            lambda state, *_: state,
            action_key=str,
            max_opponent_actions=25,
        )


def test_opponent_diversity_keeps_anchors_and_prior_order_for_ties():
    wires = [
        "move 1 1, move 1 1",
        "move 1 2, move 1 1",
        "move 1 1, move 1 2",
        "switch 3, move 1 1",
        "move 1 1, move 2 1",
        "move 1 1 mega, move 1 1",
    ]
    pairs = [(w, 1.0 / (i + 1)) for i, w in enumerate(wires)]
    assert rust_search.opponent_shortlist(pairs, 4, True) == [wires[i] for i in (0, 1, 3, 4)]
    assert rust_search.opponent_shortlist(pairs, 5, True) == [wires[i] for i in (0, 1, 3, 4, 5)]
    assert set(rust_search.opponent_shortlist(pairs, 24)) == set(wires)


def test_forced_switch_with_wait_reply_records_effective_width(monkeypatch):
    pikapro = pytest.importorskip("pikapro")
    torch = pytest.importorskip("torch")
    from vgc.rl.rust_policy import RustFactoredPolicy

    team = (
        (Path(__file__).resolve().parents[1] / "teams/md_ladder_01.packed.txt").read_text().strip()
    )
    battle = pikapro.Battle("championsvgc", [team, team], seed=[1, 2, 3, 4])
    battle.submit(0, "team 1234")
    battle.submit(1, "team 1234")
    battle.patch_public(
        {
            "turn": 3,
            "sides": [
                {
                    "active_species": ["froslass", "salamence"],
                    "force_switch": forced,
                    "mega_used": False,
                    "side_conditions": [],
                    "mons": [],
                }
                for forced in ([True, False], [False, False])
            ],
        }
    )
    assert battle.request_kind(0) == "force_switch"
    assert battle.request_kind(1) == "wait"
    root = rust_search.RustWorldRoot(battle, 0, 1, [None] * 6, [None] * 6, [[] for _ in range(6)])
    mirror = SimpleNamespace(
        hypotheses=lambda *args, **kwargs: [SimpleNamespace(weight=1.0)],
        build=lambda *args, **kwargs: root,
        last_hypothesis_audit={"searched": 1},
    )
    monkeypatch.setattr(rust_search, "clock_time_left", lambda: 4.0)
    torch.manual_seed(7)
    policy = RustFactoredPolicy(width=32, layers=1).eval()
    result, audit = rust_search.search_public_rust(
        SimpleNamespace(),
        team,
        policy,
        mirror=mirror,
        worlds=10,
        actions=8,
        seeds=4,
        iterations=100,
        opponent_actions=24,
        opponent_diversity=True,
        record_replies=True,
    )
    assert set(result.actions) <= set(map(str, battle.legal_choices(0)))
    assert result.opponent_actions == (("<wait>",),)
    assert audit["budget_trimmed"]
    assert audit["opponent_width_requested"] == 24
    assert audit["opponent_width_effective"] == 8
    assert audit["effective_world_limit"] == 6
    assert audit["effective_seed_count"] == 2
    assert audit["opponent_columns"] == [1]
    reply = audit["opponent_replies"][0]
    assert reply["kind"] == "wait"
    assert reply["selected_wires"] == reply["baseline_wires"] == ["<wait>"]
    assert reply["selected"] == reply["baseline"] == [(("raw", "<wait>"), ("pass",))]
