"""Offline action scorer invariants shared by training and paired play."""

import torch
from vgc.rl.context_head import ARMS, MoveHead


def test_history_and_target_boundaries_and_move_equivariance():
    with torch.random.fork_rng():
        torch.manual_seed(9)
        meta = torch.randn(10, 48)
        rows = dict(
            legacy=torch.ones(3, 2, 2, 2),
            context=torch.ones(3, 2, 2, 3, 2),
            order=torch.randn(3, 2, 2),
            moves=torch.randint(0, 10, (3, 2, 4)),
            matchup=torch.randn(3, 2, 4, 8),
            wind=torch.ones(3),
        )
        for arm in ARMS:
            head = MoveHead(meta, arm, torch.ones(2))
            assert not head(rows).any()
            torch.nn.init.normal_(head.net[-1].weight)
            result = head(rows)
            assert not result[:, :, 40:].any()
            same = dict(rows, labels=torch.randn(3, 2, 2), target=torch.randn(3))
            if arm != "context":
                same["context"] = torch.zeros_like(rows["context"])
            if arm != "latest":
                same["legacy"] = torch.zeros_like(rows["legacy"])
            torch.testing.assert_close(head(same), result, atol=0, rtol=0)
            swapped = dict(rows, moves=rows["moves"].flip(2), matchup=rows["matchup"].flip(2))
            torch.testing.assert_close(
                head(swapped)[:, :, :40].reshape(3, 2, 4, 10),
                result[:, :, :40].reshape(3, 2, 4, 10).flip(2),
            )
