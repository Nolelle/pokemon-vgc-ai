"""Integrated public-order and opponent-action heads for V5.3."""

from __future__ import annotations

from dataclasses import dataclass
from math import prod

import torch
from torch import nn
from torch.nn.functional import pad

from vgc.rl.context_order import CONTEXT_OBS_SIZE, CONTEXT_SHAPE
from vgc.rl.order_policy import _active_slots, _pair_tokens
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import (
    RICH_OBS_SIZE,
    BoardEncoding,
    RustFactoredPolicy,
    _MOVE_MATCHUP_DIM,
    _MOVE_SLOTS,
    _NUM_MOVE_ACTIONS,
    _VARIANTS_PER_MOVE,
    broadcast_dim,
    sum_dim,
)

_PAIR_WIDTH = prod(CONTEXT_SHAPE[2:]) + 1
_TEAM_SIZE = 6


@dataclass(frozen=True)
class V53Encoding:
    board: BoardEncoding
    evidence: torch.Tensor | None

    @property
    def context(self) -> torch.Tensor:
        return self.board.context


class V53(nn.Module):
    """Train the V4 board and heads together with contextual public order.

    The V4 arm uses the wrapped policy directly. Auxiliary logits for both
    arms come from the same head architecture so the caller can score either.
    """

    def __init__(self, base: RustFactoredPolicy, arm: str):
        super().__init__()
        if arm not in ("v4", "v53"):
            raise ValueError(f"Unknown V5.3 arm {arm!r}")
        if base.policy_version != 4:
            raise ValueError("V5.3 expects a version 4 base policy")
        self.base = base
        self.arm = arm
        width = base.width

        self.token_order = nn.Linear(_PAIR_WIDTH, width, bias=False)
        self.partner_gate = nn.Linear(width, width, bias=False)
        nn.init.zeros_(self.token_order.weight)

        self.order_head = nn.Sequential(nn.Linear(3 * width, 64), nn.SiLU(), nn.Linear(64, 1))
        self.order_prior = nn.Linear(_PAIR_WIDTH, 1, bias=False)
        nn.init.zeros_(self.order_prior.weight)
        with torch.no_grad():
            # The repeat/reverse check is correct around 88% when available.
            # A signed logit of two corresponds to about that probability.
            self.order_prior.weight[0, 0] = 2.0

        # Both actors see their pair estimates and their partner's. Slot 1
        # additionally sees the semantic embedding of slot 0's chosen action.
        move_input = 2 * width + _MOVE_MATCHUP_DIM + 2 + 4 * (_PAIR_WIDTH + 1)
        self.move_delta = nn.Sequential(
            nn.Linear(move_input, 64), nn.SiLU(), nn.Linear(64, _VARIANTS_PER_MOVE)
        )
        nn.init.zeros_(self.move_delta[-1].weight)
        nn.init.zeros_(self.move_delta[-1].bias)

        self.opponent_head = nn.Sequential(nn.Linear(3 * width, 64), nn.SiLU(), nn.Linear(64, 3))

    def encode_board(self, obs: torch.Tensor) -> V53Encoding:
        if obs.ndim != 2 or obs.size(1) not in (RICH_OBS_SIZE, CONTEXT_OBS_SIZE):
            raise ValueError("Expected batched rich or public ContextOrder observations")
        raw = obs[:, :RICH_OBS_SIZE]
        if self.arm == "v4" or obs.size(1) == RICH_OBS_SIZE:
            return V53Encoding(self.base.encode_board(raw), None)

        active = _active_slots(obs[:, :V5_OBS_SIZE])
        order = obs[:, V5_OBS_SIZE:].reshape(len(obs), *CONTEXT_SHAPE).flatten(-2)
        prior = torch.where(order[..., 0] != 0, order[..., 0], -order[..., 1])
        present = active[:, 0].any(-1).unsqueeze(2) & active[:, 1].any(-1).unsqueeze(1)
        evidence = torch.cat((prior.unsqueeze(-1), order), dim=-1) * present.unsqueeze(-1)

        def token_delta(tokens: torch.Tensor) -> torch.Tensor:
            own_slots, foe_slots = active.to(tokens.dtype).unbind(1)
            own, foe = _pair_tokens(
                own_slots @ tokens[:, :_TEAM_SIZE], foe_slots @ tokens[:, _TEAM_SIZE:]
            )
            # Other-actor gates distinguish two opposing comparisons whose
            # signs would cancel if the input were summed before pairing.
            signed = self.token_order(evidence)
            to_own = signed * (1 + self.partner_gate(foe).tanh())
            to_foe = -signed * (1 + self.partner_gate(own).tanh())
            own_delta = own_slots.mT @ (0.5 * sum_dim(to_own, 2))
            foe_delta = foe_slots.mT @ (0.5 * sum_dim(to_foe, 1))
            return torch.cat((own_delta, foe_delta), dim=1).to(tokens.dtype)

        return V53Encoding(self.base.encode_board(raw, token_delta=token_delta), evidence)

    def order_logits(self, enc: V53Encoding) -> torch.Tensor:
        """Score own Pokémon acting before each foe, in [batch, own, foe] order."""
        board = enc.board
        own, foe = _pair_tokens(
            torch.stack((board.active0, board.active1), dim=1),
            torch.stack((board.foe0, board.foe1), dim=1),
        )
        context = broadcast_dim(broadcast_dim(enc.context, 1, 2), 1, 2)
        logits = self.order_head(torch.cat((context, own, foe), dim=-1)).squeeze(-1)
        if enc.evidence is not None:
            logits = logits + self.order_prior(enc.evidence).squeeze(-1)
        return logits

    def opponent_logits(self, enc: V53Encoding) -> torch.Tensor:
        """Score move, switch and pass for each opposing active slot, in that class order."""
        foes = torch.stack((enc.board.foe0, enc.board.foe1), dim=1)
        context = broadcast_dim(enc.context, 1, 2)
        return self.opponent_head(torch.cat((context, foes, foes.flip(1)), dim=-1))

    def _move_delta(self, enc: V53Encoding, slot: int, a0: torch.Tensor | None) -> torch.Tensor:
        evidence = enc.evidence
        assert evidence is not None
        board = enc.board
        pair = torch.cat((evidence, self.order_logits(enc).tanh().unsqueeze(-1)), dim=-1)
        actor = torch.cat((pair[:, slot].flatten(1), pair[:, 1 - slot].flatten(1)), dim=-1)
        chosen = (
            torch.zeros_like(enc.context)
            if a0 is None
            else self.base._encode_slot0_action(board, a0)
        )
        shared = broadcast_dim(torch.cat((actor, chosen), dim=-1), 1, _MOVE_SLOTS)
        if slot == 0:
            moves, state, matchup = board.active0_mvs, board.active0_mfeats, board.active0_matchup
        else:
            moves, state, matchup = board.active1_mvs, board.active1_mfeats, board.active1_matchup
        assert matchup is not None
        data = torch.cat((self.base._move_repr(moves), state, matchup, shared), dim=-1)
        delta = self.move_delta(data).reshape(-1, _NUM_MOVE_ACTIONS)
        return pad(delta, (0, self.base.slot_size - _NUM_MOVE_ACTIONS))

    def slot0_logits(self, enc: V53Encoding) -> torch.Tensor:
        logits = self.base.slot0_logits(enc.board)
        return logits if enc.evidence is None else logits + self._move_delta(enc, 0, None)

    def slot1_logits(self, enc: V53Encoding, a0: torch.Tensor) -> torch.Tensor:
        logits = self.base.slot1_logits(enc.board, a0)
        return logits if enc.evidence is None else logits + self._move_delta(enc, 1, a0)

    def value_from_context(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.base.value_from_context(context)

    def preview_logits(self, enc: V53Encoding) -> torch.Tensor:
        return self.base.preview_logits(enc.board)
