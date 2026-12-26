"""The V5 training network with the same parameters and outputs, in far fewer operations.

`speed_up(model)` switches a `CampaignPolicy` (arm "v5") or a bare version 4 board network to an
equivalent forward pass:

- Everything computed from the observation alone (type matchups, speed order, masks) is done by
  `prepare`, once per position, so learning does not repeat what playing already worked out.
- Every table lookup for a Pokémon is one sum over one table, and every projection of its numbers
  is one matrix product. Summing lookups or projections before or after is the same mathematics.
- Attention is written for 13 tokens; see `fast_attention`.
- Order scores and the first slot's chosen action are reused instead of recomputed by each head.

Results differ from the original only by floating-point rounding. Live play keeps the original.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F

from selfplay.fast_attention import attention
from vgc.rl.context_order import CONTEXT_OBS_SIZE, CONTEXT_SHAPE
from vgc.rl.order_policy import _active_slots
from vgc.rl.public_history import (
    HISTORY_GLOBAL_WIDTH,
    HISTORY_MON_WIDTH,
    LAST_ATTEMPTED_MOVE,
    LAST_ELIGIBLE_MOVE,
    OUTCOME_START,
    V5_OBS_SIZE,
)
from vgc.rl.rust_policy import (
    RICH_MON_IDS,
    RICH_MON_WIDTH,
    RICH_OBS_SIZE,
    BoardEncoding,
    RustFactoredPolicy,
    sum_dim,
)
from vgc.rl.v53 import V53Encoding
from vgc.rl.v5_campaign import CampaignPolicy

MONS = 12


@dataclass(frozen=True)
class FastEncoding(V53Encoding):
    """Adds a memory for results that several heads share."""

    memo: dict


@torch.no_grad()
def prepare(base, obs: torch.Tensor) -> dict[str, torch.Tensor]:
    """Everything `encode` needs from the observations, independent of the trainable weights."""
    size = len(obs)
    mons = obs[:, : MONS * RICH_MON_WIDTH].reshape(size, MONS, RICH_MON_WIDTH)
    glob = obs[:, MONS * RICH_MON_WIDTH : RICH_OBS_SIZE]
    raw = mons[:, :, :RICH_MON_IDS].long()
    tables = (base.species_emb, base.item_emb, base.ability_emb, base.active_emb, base.move_emb)
    rows = [t.num_embeddings for t in tables]
    sp, it, ab, act = (raw[:, :, i].clamp(0, rows[i] - 1) for i in range(4))
    moves = raw[:, :, 4:8].clamp(0, rows[4] - 1)
    known = moves > 0

    # Row numbers in `_tables`: the five tables in turn, then a row of zeros for missing moves.
    start = [sum(rows[:i]) for i in range(6)]
    ids = torch.cat(
        (
            torch.stack((sp, it + start[1], ab + start[2], act + start[3]), -1),
            torch.where(known, moves + start[4], start[5]),
        ),
        -1,
    )

    state = torch.stack((mons[:, :, 66:70], mons[:, :, 70:74]), -1)
    matchup = base._compute_move_matchup(mons, glob, it, ab, act, moves[:, :6])
    shown = known.unsqueeze(-1).to(obs.dtype)
    own = (matchup * shown[:, :6]).sum(2)
    own = torch.cat((own, shown[:, :6].sum(2)), -1)
    dense = torch.cat(
        (
            mons[:, :, RICH_MON_IDS:66],
            mons[:, :, 74:],
            base._compute_speed_features(mons, glob, it, ab, act, sp=sp),
            base._compute_combat_physics(mons, glob, it, ab, act),
            (state * shown).sum(2),
            shown.sum(2),
            torch.cat((own, torch.zeros_like(own)), 1),
        ),
        -1,
    )

    # Which token stands in each active position: ours 0 and 1, then theirs 0 and 1.
    place = torch.stack((act == 1, act == 2), 1).to(obs.dtype)
    pick = obs.new_zeros(size, 4, 1 + MONS)
    pick[:, :2, 1:7] = place[:, :, :6]
    pick[:, 2:, 7:] = place[:, :, 6:]
    mine = place[:, :, :6].transpose(0, 1)
    out = dict(
        ids=ids.int(),
        dense=dense,
        glob=glob.contiguous(),
        pick=pick,
        moves=torch.stack([(moves[:, :6] * m.long().unsqueeze(-1)).sum(1) for m in mine], 1).int(),
        state=torch.stack([(state[:, :6] * m[:, :, None, None]).sum(1) for m in mine], 1),
        matchup=torch.stack([(matchup * m[:, :, None, None]).sum(1) for m in mine], 1),
    )
    if obs.size(1) == RICH_OBS_SIZE:
        return out

    active = _active_slots(obs[:, :V5_OBS_SIZE])
    order = obs[:, V5_OBS_SIZE:].reshape(size, *CONTEXT_SHAPE).flatten(-2)
    prior = torch.where(order[..., 0] != 0, order[..., 0], -order[..., 1])
    present = active[:, 0].any(-1).unsqueeze(2) & active[:, 1].any(-1).unsqueeze(1)
    evidence = torch.cat((prior.unsqueeze(-1), order), -1) * present.unsqueeze(-1)
    slots = obs.new_zeros(size, 4, MONS)
    slots[:, :2, :6] = active[:, 0].to(obs.dtype)
    slots[:, 2:, 6:] = active[:, 1].to(obs.dtype)

    living = active.any(dim=2).flatten(1).unsqueeze(-1)
    end = V5_OBS_SIZE - HISTORY_GLOBAL_WIDTH
    history = obs[:, RICH_OBS_SIZE:end].reshape(size, MONS, HISTORY_MON_WIDTH)
    used = history[..., LAST_ELIGIBLE_MOVE : LAST_ATTEMPTED_MOVE + 1].long()
    used = used.clamp(0, rows[4] - 1)
    # Rows of `_history_table`: one block per meaning of the move, then a row of zeros.
    block = torch.arange(2, device=obs.device) * rows[4]
    used = torch.where((used > 0) & living, used + block, 2 * rows[4])
    weather = obs[:, None, end:V5_OBS_SIZE].expand(-1, MONS, -1)
    past = torch.cat((history[..., OUTCOME_START:], weather), -1) * living
    return dict(**out, evidence=evidence, slots=slots, used=used.int(), past=past)


def _trained(table):
    """A table's weights, with the padding row out of training as `nn.Embedding` keeps it."""
    if table.padding_idx != 0:
        return table.weight
    return torch.cat((table.weight[:1].detach(), table.weight[1:]))


class _Freezable:
    _frozen = None

    def freeze_tables(self) -> None:
        """Keep the tables of the current weights until the next call; for play only."""
        self._frozen = None
        with torch.no_grad():
            self._frozen = self._tables()

    def thaw_tables(self) -> None:
        """Work the tables out afresh again, as learning needs."""
        self._frozen = None


class FastBase(_Freezable, RustFactoredPolicy):
    """The board network. On its own it plays the older models that have no history inputs."""

    _moves = None

    def _move_repr(self, mvs):
        return F.embedding(mvs, self._moves)

    def _tables(self):
        known = torch.ones_like(self.move_meta[:, :1])
        known[0] = 0
        moves = _trained(self.move_emb) + self.move_meta_proj(self.move_meta) * known
        others = (self.species_emb, self.item_emb, self.ability_emb, self.active_emb)
        table = torch.cat((*map(_trained, others), moves, moves.new_zeros(1, self.width)))
        state, matchup = self.move_state_proj, self.move_matchup_proj
        plain = (self.mon_scalars, self.speed_proj, self.combat_phys_proj)
        dense = torch.cat(
            (
                *(p.weight for p in plain),
                state.weight,
                state.bias[:, None],
                matchup.weight,
                matchup.bias[:, None],
            ),
            1,
        )
        return moves, table, dense, sum(p.bias for p in plain)

    def _tokens(self, x, tables):
        self._moves, table, dense, bias = tables
        tokens = F.embedding_bag(x["ids"].flatten(0, 1), table, mode="sum")
        tokens = tokens + F.linear(x["dense"].flatten(0, 1), dense, bias)
        return tokens.view(-1, MONS, self.width) + self.side_emb(self.side_ids)

    def _board(self, x, tokens):
        glob = self.global_proj(x["glob"]).unsqueeze(1)
        encoded = self.board(torch.cat((glob, tokens), 1))
        return BoardEncoding(
            encoded[:, 0],
            encoded[:, 1:7],
            *(x["pick"] @ encoded).unbind(1),
            *x["moves"].unbind(1),
            *x["state"].unbind(1),
            *x["matchup"].unbind(1),
        )

    def encode(self, x: dict[str, torch.Tensor]) -> BoardEncoding:
        """Encode boards from the output of `prepare`; history in it is ignored."""
        return self._board(x, self._tokens(x, self._frozen or self._tables()))

    def encode_board(self, obs):
        return self.encode(prepare(self, obs))


class FastPolicy(_Freezable, CampaignPolicy):
    """`CampaignPolicy` (arm "v5") with the forward pass described above."""

    def _tables(self):
        base, history = self.base, self.history_proj
        tables = base._tables()
        first, second, past = history.weight.split(
            (base.width, base.width, history.in_features - 2 * base.width), 1
        )
        moves = getattr(history, "move_scale", 1.0) * tables[0]
        used = torch.cat((moves @ first.T, moves @ second.T, moves.new_zeros(1, base.width)))
        return tables, used, past

    def encode_board(self, obs):
        if obs.ndim != 2 or obs.size(1) not in (RICH_OBS_SIZE, CONTEXT_OBS_SIZE):
            raise ValueError("Expected batched rich or public ContextOrder observations")
        return self.encode(prepare(self.base, obs))

    def encode(self, x: dict[str, torch.Tensor]) -> FastEncoding:
        """Encode boards from the output of `prepare`."""
        tables, used, past = self._frozen or self._tables()
        tokens = self.base._tokens(x, tables)
        evidence = x.get("evidence")
        if evidence is not None:
            own, foe = (x["slots"] @ tokens).split(2, 1)
            signed = self.token_order(evidence)
            to_own = signed * (1 + self.partner_gate(foe).tanh()).unsqueeze(1)
            to_foe = -signed * (1 + self.partner_gate(own).tanh()).unsqueeze(2)
            delta = torch.cat((0.5 * sum_dim(to_own, 2), 0.5 * sum_dim(to_foe, 1)), 1)
            spent = F.embedding_bag(x["used"].flatten(0, 1), used, mode="sum")
            spent = spent + F.linear(x["past"].flatten(0, 1), past)
            tokens = tokens + x["slots"].mT @ delta + spent.view_as(tokens)
        return FastEncoding(self.base._board(x, tokens), evidence, {})

    def order_logits(self, enc):
        if "order" not in enc.memo:
            enc.memo["order"] = super().order_logits(enc)
        return enc.memo["order"]


class LeanEncoder(torch.nn.Module):
    """The pre-norm ReLU `nn.TransformerEncoder`, with attention made for 13 tokens."""

    def __init__(self, encoder):
        super().__init__()
        for x in encoder.layers:
            plain = x.norm_first and x.activation is F.relu and x.self_attn.batch_first
            if not plain or x.training or encoder.norm is not None:
                raise ValueError("Unsupported transformer layer")
        self.layers = encoder.layers

    def forward(self, x):
        batch, tokens, width = x.shape
        for layer in self.layers:
            attn = layer.self_attn
            y = layer.norm1(x).view(-1, width)
            y = F.linear(y, attn.in_proj_weight, attn.in_proj_bias)
            x = x + attn.out_proj(attention(y, tokens, attn.num_heads)).view_as(x)
            y = layer.norm2(x).view(-1, width)
            x = x + layer.linear2(F.relu(layer.linear1(y))).view_as(x)
        return x


def speed_up(model):
    """Switch `model` in place; its parameters, their names and its outputs stay the same."""
    base = model if isinstance(model, RustFactoredPolicy) else model.base
    if type(base) is not RustFactoredPolicy or base.policy_version != 4:
        raise ValueError("Expected a version 4 board network")
    if model is not base:
        if type(model) is not CampaignPolicy or model.arm != "v5":
            raise ValueError("Expected a V5 campaign policy")
        model.__class__ = FastPolicy
    base.board = LeanEncoder(base.board)
    base.__class__ = FastBase
    return model
