"""Small offline scorers over legal pairs and frozen public V5.3 features."""

from __future__ import annotations

import torch
from torch import nn
from torch.nn.functional import one_hot

from vgc.rl.context_order import CONTEXT_OBS_SIZE
from vgc.rl.order_policy import _active_slots
from vgc.rl.public_history import (
    HISTORY_GLOBAL_WIDTH,
    HISTORY_MON_WIDTH,
    LAST_ATTEMPTED_MOVE,
    LAST_ELIGIBLE_MOVE,
    ORDER_START,
    OUTCOME_START,
    V5_OBS_SIZE,
)
from vgc.rl.rust_policy import (
    RICH_GLOBAL_DIM,
    RICH_OBS_SIZE,
    _MOVE_MATCHUP_DIM,
    _MOVE_META_DIM_V4,
    _MOVE_SLOTS,
    _NUM_MOVE_ACTIONS,
    _NUM_SWITCH_ACTIONS,
    _PASS_ACTION,
    _VARIANTS_PER_MOVE,
)
from vgc.rl.v53 import V53

_TARGETS = _VARIANTS_PER_MOVE // 2
_STATE_EXTRA = (
    RICH_GLOBAL_DIM
    + 4 * (HISTORY_MON_WIDTH - OUTCOME_START + _MOVE_META_DIM_V4)
    + HISTORY_GLOBAL_WIDTH
    + CONTEXT_OBS_SIZE
    - V5_OBS_SIZE
    + 4  # estimated order for each active own/foe pair
)
_ACTION_EXTRA = (
    _MOVE_META_DIM_V4
    + _MOVE_MATCHUP_DIM
    + 2  # move PP and disabled state
    + _TARGETS
    + 1  # mega
    + 3  # move / switch / pass
    + 2  # repeat either prior move
    + 1  # policy score
)


@torch.no_grad()
def features(
    model: V53, obs: torch.Tensor, actions: torch.Tensor, *, erase_order: bool = False
) -> torch.Tensor:
    """Encode each pair independently from one observation available to the acting seat.

    The caller validates legality. Candidate and team/move row indices serve only
    to gather the relevant features. The two slots get policy scores evaluated
    with the same board and a fixed pass in the slot-1 conditioning input.
    """
    if obs.ndim != 2 or obs.size(1) != CONTEXT_OBS_SIZE:
        raise ValueError("Expected a batch of public ContextOrder observations")
    if actions.shape != (len(obs), 4, 2) or actions.dtype != torch.long:
        raise ValueError("Expected four pairs of long action indices per observation")
    if ((actions < 0) | (actions >= model.base.slot_size)).any():
        raise ValueError("Action index outside the policy action space")
    if model.training:
        raise ValueError("Use a frozen V5.3 model in evaluation mode")
    base = model.base
    if len(obs) == 0:
        width = 3 * base.width + _STATE_EXTRA + 2 * _ACTION_EXTRA
        return torch.empty((0, 4, width), device="cpu", dtype=torch.float32)

    obs = obs.to(device=base.device, dtype=base.species_emb.weight.dtype)
    actions = actions.to(device=base.device)
    if erase_order:
        obs = obs.clone()
    history = obs[:, RICH_OBS_SIZE : V5_OBS_SIZE - HISTORY_GLOBAL_WIDTH]
    history = history.unflatten(-1, (2, _NUM_SWITCH_ACTIONS, HISTORY_MON_WIDTH))
    context_order = obs[:, V5_OBS_SIZE:]
    if erase_order:
        # Apply the ablation before encoding so logits and tokens cannot carry
        # a copy of the erased contextual evidence into the experiment.
        context_order.zero_()
        history[..., ORDER_START:] = 0

    enc = model.encode_board(obs)
    board = enc.board
    active_history = _active_slots(obs[:, :V5_OBS_SIZE]).to(obs.dtype) @ history
    history_ids = active_history[..., :OUTCOME_START].long().clamp(0, len(base.move_meta) - 1)
    last_move = base.move_meta[history_ids[..., LAST_ATTEMPTED_MOVE]]
    history_features = torch.cat((active_history[..., OUTCOME_START:], last_move), dim=-1)
    state = torch.cat(
        (
            enc.context,
            obs[:, RICH_OBS_SIZE - RICH_GLOBAL_DIM : RICH_OBS_SIZE],
            history_features.flatten(1),
            obs[:, V5_OBS_SIZE - HISTORY_GLOBAL_WIDTH : V5_OBS_SIZE],
            context_order,
            model.order_logits(enc).tanh().flatten(1),
        ),
        dim=-1,
    )

    slot_scores = (
        model.slot0_logits(enc),
        model.slot1_logits(
            enc, torch.full((len(obs),), _PASS_ACTION, device=obs.device, dtype=torch.long)
        ),
    )
    rows = torch.arange(len(obs), device=obs.device)[:, None]
    parts = [state[:, None, :].expand(-1, actions.size(1), -1)]
    for slot, (moves, move_state, matchup) in enumerate(
        (
            (board.active0_mvs, board.active0_mfeats, board.active0_matchup),
            (board.active1_mvs, board.active1_mfeats, board.active1_matchup),
        )
    ):
        assert matchup is not None
        index = actions[:, :, slot]
        is_move = index < _NUM_MOVE_ACTIONS
        is_switch = (index >= _NUM_MOVE_ACTIONS) & (index < _PASS_ACTION)
        move_row = (index // _VARIANTS_PER_MOVE).clamp(max=_MOVE_SLOTS - 1)
        move_id = moves[rows, move_row]
        switch_row = (index - _NUM_MOVE_ACTIONS).clamp(0, _NUM_SWITCH_ACTIONS - 1)
        is_move = is_move.unsqueeze(-1)
        is_switch = is_switch.unsqueeze(-1)
        semantic = (
            base._move_repr(move_id) * is_move + board.own_tokens[rows, switch_row] * is_switch
        )
        variant = index % _VARIANTS_PER_MOVE
        prior = history_ids[:, 0, slot][:, None, [LAST_ELIGIBLE_MOVE, LAST_ATTEMPTED_MOVE]]
        repeat = (move_id.unsqueeze(-1) == prior) & (prior != 0) & is_move
        parts.append(
            torch.cat(
                (
                    semantic,
                    base.move_meta[move_id] * is_move,
                    matchup[rows, move_row] * is_move,
                    move_state[rows, move_row] * is_move,
                    one_hot(variant % _TARGETS, _TARGETS) * is_move,
                    (variant >= _TARGETS).unsqueeze(-1) & is_move,
                    torch.cat((is_move, is_switch, ~(is_move | is_switch)), dim=-1),
                    repeat,
                    slot_scores[slot].gather(-1, index).unsqueeze(-1) / 5,
                ),
                dim=-1,
            )
        )
    return torch.cat(parts, dim=-1).to(device="cpu", dtype=torch.float32)


class Scorer(nn.Module):
    """Score pairs jointly or add two independent, state-aware slot scores."""

    def __init__(self, width: int, *, joint: bool = True):
        super().__init__()
        board_width, remainder = divmod(width - _STATE_EXTRA - 2 * _ACTION_EXTRA, 3)
        if board_width < 1 or remainder:
            raise ValueError("Expected V5.4 feature width")
        self.state_width = board_width + _STATE_EXTRA
        self.action_width = board_width + _ACTION_EXTRA
        if joint:
            self.pair = nn.Sequential(nn.Linear(width, 24), nn.SiLU(), nn.Linear(24, 1))
        else:
            self.pair = None
            slot_width = self.state_width + self.action_width
            self.slots = nn.ModuleList(
                nn.Sequential(nn.Linear(slot_width, 16), nn.SiLU(), nn.Linear(16, 1))
                for _ in range(2)
            )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.pair is not None:
            return self.pair(x).squeeze(-1)
        state, first, second = x.split((self.state_width, self.action_width, self.action_width), -1)
        return (
            self.slots[0](torch.cat((state, first), dim=-1))
            + self.slots[1](torch.cat((state, second), dim=-1))
        ).squeeze(-1)
