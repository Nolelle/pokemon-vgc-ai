"""Matched V4 and V5 policies for the public-history training campaign."""

from __future__ import annotations

import torch
from torch import nn

from vgc.rl.context_order import CONTEXT_OBS_SIZE, CONTEXT_SHAPE
from vgc.rl.order_policy import _active_slots, _pair_tokens
from vgc.rl.public_history import (
    HISTORY_GLOBAL_WIDTH,
    HISTORY_MON_WIDTH,
    LAST_ATTEMPTED_MOVE,
    LAST_ELIGIBLE_MOVE,
    OUTCOME_START,
    V5_OBS_SIZE,
)
from vgc.rl.rust_policy import RICH_OBS_SIZE, RustFactoredPolicy, sum_dim
from vgc.rl.v53 import _TEAM_SIZE, V53, V53Encoding


class CampaignPolicy(V53):
    """Add public observations to the Pokémon tokens before board attention.

    Both arms carry the same parameters and heads. V4 uses the rich board
    alone, and V5 learns from both per-Pokémon history and contextual order.
    Either arm can encode the champion's rich-only team preview.
    """

    def __init__(self, base: RustFactoredPolicy, arm: str):
        if arm not in ("v4", "v5"):
            raise ValueError(f"Unknown campaign arm {arm!r}")
        super().__init__(base, "v4" if arm == "v4" else "v53")
        self.arm = arm
        history_width = 2 * base.width + HISTORY_MON_WIDTH - OUTCOME_START + HISTORY_GLOBAL_WIDTH
        self.history_proj = nn.Linear(history_width, base.width, bias=False)
        nn.init.zeros_(self.history_proj.weight)

    def _history_delta(self, obs: torch.Tensor, living: torch.Tensor) -> torch.Tensor:
        history = obs[:, RICH_OBS_SIZE : V5_OBS_SIZE - HISTORY_GLOBAL_WIDTH].reshape(
            len(obs), 2 * _TEAM_SIZE, HISTORY_MON_WIDTH
        )
        # Give the two move IDs separate meanings, reusing the board's move
        # representation and leaving unreported moves at zero.
        ids = history[..., LAST_ELIGIBLE_MOVE : LAST_ATTEMPTED_MOVE + 1].long()
        ids = ids.clamp(0, self.base.move_emb.num_embeddings - 1)
        moves = self.base._move_repr(ids) * (ids > 0).unsqueeze(-1)
        weather = obs[:, None, V5_OBS_SIZE - HISTORY_GLOBAL_WIDTH : V5_OBS_SIZE].expand(
            -1, 2 * _TEAM_SIZE, -1
        )
        features = torch.cat((moves.flatten(-2), history[..., OUTCOME_START:], weather), dim=-1)
        return self.history_proj(features) * living.unsqueeze(-1)

    def encode_board(self, obs: torch.Tensor) -> V53Encoding:
        if obs.ndim != 2 or obs.size(1) not in (RICH_OBS_SIZE, CONTEXT_OBS_SIZE):
            raise ValueError("Expected batched rich or public ContextOrder observations")
        if self.arm == "v4" or obs.size(1) == RICH_OBS_SIZE:
            return super().encode_board(obs)

        active = _active_slots(obs[:, :V5_OBS_SIZE])
        living = active.any(dim=2).flatten(1)
        order = obs[:, V5_OBS_SIZE:].reshape(len(obs), *CONTEXT_SHAPE).flatten(-2)
        prior = torch.where(order[..., 0] != 0, order[..., 0], -order[..., 1])
        present = active[:, 0].any(-1).unsqueeze(2) & active[:, 1].any(-1).unsqueeze(1)
        evidence = torch.cat((prior.unsqueeze(-1), order), dim=-1) * present.unsqueeze(-1)

        def token_delta(tokens: torch.Tensor) -> torch.Tensor:
            own_slots, foe_slots = active.to(tokens.dtype).unbind(1)
            own, foe = _pair_tokens(
                own_slots @ tokens[:, :_TEAM_SIZE], foe_slots @ tokens[:, _TEAM_SIZE:]
            )
            # Keep V5.3's separate comparisons with each opposing actor.
            signed = self.token_order(evidence)
            to_own = signed * (1 + self.partner_gate(foe).tanh())
            to_foe = -signed * (1 + self.partner_gate(own).tanh())
            own_delta = own_slots.mT @ (0.5 * sum_dim(to_own, 2))
            foe_delta = foe_slots.mT @ (0.5 * sum_dim(to_foe, 1))
            order_delta = torch.cat((own_delta, foe_delta), dim=1)
            return (order_delta + self._history_delta(obs, living)).to(tokens.dtype)

        board = self.base.encode_board(obs[:, :RICH_OBS_SIZE], token_delta=token_delta)
        return V53Encoding(board, evidence)
