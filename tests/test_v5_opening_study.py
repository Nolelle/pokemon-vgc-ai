"""Critical pairing contracts for V5 turn-one alternatives."""

import numpy as np
import torch

from offline.v5_opening_study import (
    TEAM,
    continue_cases,
    forced_preview,
    opening_schedule,
    policy_opening,
)
from selfplay.v5_teacher_data import PublicGame, SearchBudget, choose_preview
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v5_live import V5LivePolicy


def test_opening_schedule_holds_opponent_fixed_across_leads():
    rows = opening_schedule([("team A", 1), ("team B", 1)], 2, 2, 13)
    assert len(rows) == 8
    for first, second in zip(rows[::2], rows[1::2], strict=True):
        assert first["lead"] != second["lead"]
        assert all(first[k] == second[k] for k in first if k != "lead")
    assert [row["side"] for row in rows].count(0) == [row["side"] for row in rows].count(1)


def test_terminal_pairing_does_not_depend_on_candidate_order():
    torch.manual_seed(9)
    policy = V5LivePolicy(
        CampaignPolicy(RustFactoredPolicy(width=64, layers=2), "v5").eval(), arm_label="C"
    )
    team = TEAM.read_text().strip()
    with ReplicaRustWorker() as worker:
        game = PublicGame(
            worker,
            "opening-pair-test",
            [team, team],
            [1, 2, 3, 4],
            SearchBudget(worlds=1, actions=2),
        )
        our_preview, brought = forced_preview(game, 0, policy, team, "Froslass/Sneasler")
        assert brought[:2] == ["Froslass", "Sneasler"]
        game.step({0: our_preview, 1: choose_preview(game, 1, policy, np.random.default_rng(21))})
        wires, _ = policy_opening(game, 0, policy)
        root = game.battle.fork()
        game.close()
    a, b = wires[:2]
    first = continue_cases(policy, [(root, 0, [a, b, a, b])], 2, 37, batch=2)
    second = continue_cases(policy, [(root, 0, [b, a, b, a])], 2, 37, batch=2)
    # Reordering treatment wires cannot change corresponding terminal outcomes,
    # first-resolution faints, opponent replies, or terminal simulator/action seeds.
    permutation = [1, 0, 3, 2]
    np.testing.assert_array_equal(first[0], second[0][:, :, permutation])
    np.testing.assert_array_equal(first[1], second[1][:, :, permutation])
    assert first[2] == second[2]
    np.testing.assert_array_equal(first[3], second[3])
    np.testing.assert_array_equal(first[4], second[4])
    assert first[5] == second[5] == 4
