"""Frozen-board matched move adjustments for the offline V5.1 experiment."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn import functional as F

ARMS = ("masked", "latest", "context")


def evidence(r, arm):
    if arm == "masked":
        return torch.zeros_like(r["context"])
    if arm == "latest":
        # Legacy comparisons have no separate records under alternative winds.
        return F.pad(r["legacy"].unsqueeze(-2), (0, 0, 0, 2))
    if arm != "context":
        raise ValueError(arm)
    return r["context"]


def actor_input(r, arm, weights):
    # Both slots receive their own order, their partner's and the two opponents'
    # identities by active position. No historical move names or labels are inputs.
    e = evidence(r, arm)
    raw = r["order"]
    shift = e[..., 0, :] @ weights
    corrected = (raw + shift).sigmoid()
    info = torch.cat(
        [raw.sigmoid().unsqueeze(-1), corrected.unsqueeze(-1), e.flatten(-2)], -1
    ).flatten(2)
    return torch.cat([info, info.flip(1), r["wind"][:, None, None].expand(-1, 2, 1)], -1)


class MoveHead(nn.Module):
    """One shared adjustment per move and target/mega variant, with zero initial effect."""

    def __init__(self, meta, arm, weights):
        super().__init__()
        self.arm = arm
        self.register_buffer("weights", weights.detach().clone())
        self.register_buffer("meta", meta.detach().clone(), persistent=False)
        self.net = nn.Sequential(
            nn.Linear(meta.size(-1) + 8 + 33, 24), nn.SiLU(), nn.Linear(24, 10)
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, r):
        info = actor_input(r, self.arm, self.weights)
        move = torch.cat(
            (self.meta[r["moves"]], r["matchup"], info.unsqueeze(-2).expand(-1, -1, 4, -1)), dim=-1
        )
        delta = self.net(move).flatten(2)
        # Leave switch/pass scores unchanged. Move slot order is equivariant.
        return F.pad(delta, (0, 7))
