"""Offline experiment with public action-order comparisons in the board encoder."""

from __future__ import annotations

import torch
from torch import nn

from vgc.rl.public_history import HISTORY_GLOBAL_WIDTH, HISTORY_MON_WIDTH, ORDER_START, V5_OBS_SIZE
from vgc.rl.rust_policy import (
    RICH_MON_WIDTH,
    RICH_OBS_SIZE,
    RICH_SIDE_WIDTH,
    BoardEncoding,
    RustFactoredPolicy,
)

_TEAM_SIZE = 6
_ACTIVE_COUNT = 2
_BOARD_MON_SIZE = 2 * _TEAM_SIZE * RICH_MON_WIDTH
_TRICK_ROOM_INDEX = _BOARD_MON_SIZE + 2 * RICH_SIDE_WIDTH + 13


def _active_slots(obs: torch.Tensor) -> torch.Tensor:
    if obs.ndim != 2 or obs.size(1) != V5_OBS_SIZE:
        raise ValueError("Expected a batch of public v5 observations, including visible history")
    mons = obs[:, :_BOARD_MON_SIZE].reshape(-1, 2, _TEAM_SIZE, RICH_MON_WIDTH)
    slots = torch.arange(1, _ACTIVE_COUNT + 1, device=obs.device).view(1, 1, -1, 1)
    living = (mons[..., 8] > 0.5) & (mons[..., 11] < 0.5)
    return (mons[..., 3].unsqueeze(2) == slots) & living.unsqueeze(2)


def _prior_order(obs: torch.Tensor, active: torch.Tensor) -> torch.Tensor:
    history = obs[:, RICH_OBS_SIZE:-HISTORY_GLOBAL_WIDTH].reshape(
        -1, 2 * _TEAM_SIZE, HISTORY_MON_WIDTH
    )
    own_order = history[:, :_TEAM_SIZE, ORDER_START : ORDER_START + 2 * _ACTIVE_COUNT]
    order = active[:, 0].to(obs.dtype) @ own_order
    order = order.unflatten(-1, (2, _ACTIVE_COUNT)).transpose(-1, -2)
    return order * active[:, 1].any(-1)[:, None, :, None]


def prior_order(obs: torch.Tensor) -> torch.Tensor:
    """Return signed comparisons in [batch, own slot, foe slot, normal/Trick Room] order."""
    return _prior_order(obs, _active_slots(obs))


def _pair_tokens(own: torch.Tensor, foe: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return (
        own.unsqueeze(2).expand(-1, -1, _ACTIVE_COUNT, -1),
        foe.unsqueeze(1).expand(-1, _ACTIVE_COUNT, -1, -1),
    )


class OrderPolicy(nn.Module):
    """Matched policy arms with a shared transformation for all active pairs.

    Arm A receives zero order features. Arms B and C receive public order. The
    caller decides which arm trains the auxiliary order head.
    """

    def __init__(self, base: RustFactoredPolicy, arm: str):
        super().__init__()
        if arm not in ("A", "B", "C"):
            raise ValueError(f"Unknown order policy arm {arm!r}")
        self.base = base
        self.arm = arm
        width = base.width
        self.pair_delta = nn.Sequential(
            nn.Linear(2 * width + 3, width),
            nn.SiLU(),
            nn.Linear(width, width, bias=False),
        )
        nn.init.zeros_(self.pair_delta[-1].weight)
        self.order_head = nn.Sequential(nn.Linear(3 * width, width), nn.SiLU(), nn.Linear(width, 1))

    def encode_board(self, obs: torch.Tensor) -> BoardEncoding:
        active = _active_slots(obs)
        order = _prior_order(obs, active)
        if self.arm == "A":
            order = torch.zeros_like(order)
        room = obs[:, _TRICK_ROOM_INDEX].bool().to(obs.dtype)[:, None, None, None]
        room = room.expand_as(order[..., :1])
        pair_present = active[:, 0].any(-1).unsqueeze(2) & active[:, 1].any(-1).unsqueeze(1)

        def token_delta(tokens: torch.Tensor) -> torch.Tensor:
            own_slots = active[:, 0].to(tokens.dtype)
            foe_slots = active[:, 1].to(tokens.dtype)
            own, foe = _pair_tokens(
                own_slots @ tokens[:, :_TEAM_SIZE], foe_slots @ tokens[:, _TEAM_SIZE:]
            )
            to_own = self.pair_delta(torch.cat((own, foe, order, room), dim=-1))
            to_foe = self.pair_delta(torch.cat((foe, own, -order, room), dim=-1))
            present = pair_present.unsqueeze(-1)
            own_delta = own_slots.mT @ (to_own * present).sum(2)
            foe_delta = foe_slots.mT @ (to_foe * present).sum(1)
            return torch.cat((own_delta, foe_delta), dim=1).to(tokens.dtype)

        return self.base.encode_board(obs[:, :RICH_OBS_SIZE], token_delta=token_delta)

    def order_logits(self, enc: BoardEncoding) -> torch.Tensor:
        """Score whether each own active moves before the corresponding foe."""
        own, foe = _pair_tokens(
            torch.stack((enc.active0, enc.active1), 1), torch.stack((enc.foe0, enc.foe1), 1)
        )
        context = enc.context[:, None, None, :].expand_as(own)
        return self.order_head(torch.cat((context, own, foe), dim=-1)).squeeze(-1)
