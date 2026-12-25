"""Live Showdown inference and hidden-information search support for V5 policies."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pikapro
import torch
from torch import nn

from vgc.mechanics_state import snapshot_battle
from vgc.models import PolicyConfig
from vgc.rl.context_order import CONTEXT_OBS_SIZE, ContextOrder
from vgc.rl.live_mirror import MirrorHypothesis, mirror_side
from vgc.rl.public_history import _Attempt, _Stint
from vgc.rl.rust_policy import (
    SUPPORTED_RUST_POLICY_VERSIONS,
    BoardEncoding,
    RustFactoredPolicy,
    champions_dex_sizes,
    expand_dex_embeddings,
    load_rust_policy,
)
from vgc.rl.rust_search import (
    RustExactMirror,
    RustWorldRoot,
    _build_rust_patch_dict,
    _foe_public_knowledge,
    _opponent_sets,
    _our_public_knowledge,
    _pack_sets,
    _team_preview_order,
)
from vgc.rl.v5_campaign import CampaignPolicy


def _scale_history_moves(
    module: nn.Module, args: tuple[torch.Tensor, ...]
) -> tuple[torch.Tensor, ...]:
    """Match ``train_v5_extended.scale_moves`` when replaying scaled V5 arms."""
    x = args[0]
    width = 2 * module.out_features
    return (torch.cat((x[..., :width] * module.move_scale, x[..., width:]), dim=-1),)


@dataclass(frozen=True)
class V5LiveEncoding:
    """Batch-indexable and batch-expandable wrapper around ``V53Encoding``."""

    board: BoardEncoding
    evidence: torch.Tensor | None

    @property
    def context(self) -> torch.Tensor:
        return self.board.context

    def index(self, idx: torch.Tensor) -> V5LiveEncoding:
        return V5LiveEncoding(
            board=self.board.index(idx),
            evidence=self.evidence[idx] if self.evidence is not None else None,
        )

    def expand_batch(self, n: int) -> V5LiveEncoding:
        return V5LiveEncoding(
            board=self.board.expand_batch(n),
            evidence=(
                self.evidence.expand(n, -1, -1, -1)
                if self.evidence is not None
                else None
            ),
        )


class V5LivePolicy(nn.Module):
    """Expose the ``RustFactoredPolicy`` inference interface over a V5 ``CampaignPolicy``."""

    def __init__(
        self,
        model: CampaignPolicy,
        *,
        arm_label: str,
        move_scale: float | None = None,
        games: int | None = None,
    ) -> None:
        super().__init__()
        self.model = model
        self.arm_label = str(arm_label)
        self.move_scale = float(move_scale) if move_scale is not None else None
        self.games = int(games) if games is not None else None

    @property
    def device(self) -> torch.device:
        return self.model.base.device

    @property
    def slot_size(self) -> int:
        return self.model.base.slot_size

    @property
    def preview_size(self) -> int:
        return self.model.base.preview_size

    @property
    def preview_orders(self) -> torch.Tensor:
        return self.model.base.preview_orders

    @property
    def format_id(self) -> str:
        return self.model.base.format_id

    @property
    def layers(self) -> int:
        return self.model.base.layers

    @property
    def width(self) -> int:
        return self.model.base.width

    @property
    def expects_context_obs(self) -> bool:
        return self.model.arm == "v5"

    def encode_board(self, obs: torch.Tensor) -> V5LiveEncoding:
        enc = self.model.encode_board(obs)
        return V5LiveEncoding(board=enc.board, evidence=enc.evidence)

    def value_from_context(self, context: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        return self.model.value_from_context(context)

    def preview_logits(self, enc: V5LiveEncoding) -> torch.Tensor:
        return self.model.preview_logits(enc)

    def slot0_logits(self, enc: V5LiveEncoding) -> torch.Tensor:
        return self.model.slot0_logits(enc)

    def slot1_logits(self, enc: V5LiveEncoding, a0: torch.Tensor) -> torch.Tensor:
        return self.model.slot1_logits(enc, a0)

    @torch.no_grad()
    def values_from_obs(self, obs_np: np.ndarray) -> np.ndarray:
        if len(obs_np) == 0:
            return np.empty(0, dtype=np.float32)
        x = torch.from_numpy(np.ascontiguousarray(obs_np, dtype=np.float32)).to(self.device)
        enc = self.encode_board(x)
        val, _ = self.value_from_context(enc.context)
        return val.cpu().numpy()

    @torch.no_grad()
    def top_joint_actions(
        self,
        obs_1d: np.ndarray,
        factored_mask: np.ndarray,
        min_switches: int,
        space: pikapro.ActionSpace,
        *,
        limit: int = 8,
    ) -> tuple[list[tuple[int, int]], np.ndarray, float]:
        """Rank legal joint ``(a0, a1)`` pairs by exact autoregressive log-probability."""
        obs_arr = np.ascontiguousarray(obs_1d, dtype=np.float32)
        if self.expects_context_obs and obs_arr.shape != (CONTEXT_OBS_SIZE,):
            raise ValueError(
                f"V5 policy expects {CONTEXT_OBS_SIZE}-float ContextOrder observation, "
                f"got shape {obs_arr.shape}"
            )
        s = self.slot_size
        x = torch.from_numpy(obs_arr).unsqueeze(0).to(self.device)
        enc = self.encode_board(x)
        val, _ = self.value_from_context(enc.context)
        value_f = float(val[0].item())

        m0 = np.asarray(factored_mask[:s], dtype=bool)
        legal_a0 = np.flatnonzero(m0)
        if len(legal_a0) == 0:
            return [], np.empty(0, dtype=np.float64), value_f

        l0 = self.slot0_logits(enc)[0].cpu().numpy()
        l0_masked = np.where(m0, l0, -1e9)
        lp0 = l0_masked - float(np.max(l0_masked))
        lp0 = lp0 - float(np.log(np.sum(np.exp(lp0[m0]))))

        a0_order = legal_a0[np.argsort(-lp0[legal_a0], kind="stable")][: max(limit, 8)]
        n0 = len(a0_order)
        m1_batch = space.pair_mask(
            np.broadcast_to(factored_mask[None, :], (n0, len(factored_mask))),
            np.full(n0, min_switches, dtype=np.uint8),
            a0_order,
        )
        enc_rep = enc.expand_batch(n0)
        a0_t = torch.from_numpy(a0_order.astype(np.int64)).to(self.device)
        l1_batch = self.slot1_logits(enc_rep, a0_t).cpu().numpy()

        scored: list[tuple[float, int, int]] = []
        for idx, a0_val in enumerate(a0_order):
            m1 = m1_batch[idx]
            legal_a1 = np.flatnonzero(m1)
            if len(legal_a1) == 0:
                continue
            l1 = np.where(m1, l1_batch[idx], -1e9)
            l1_shift = l1 - float(np.max(l1[m1]))
            log_z = float(np.log(np.sum(np.exp(l1_shift[m1]))))
            for a1_val in legal_a1:
                joint_lp = float(lp0[a0_val]) + float(l1_shift[a1_val] - log_z)
                scored.append((joint_lp, int(a0_val), int(a1_val)))

        scored.sort(key=lambda item: -item[0])
        top = scored[:limit]
        if not top:
            return [], np.empty(0, dtype=np.float64), value_f
        top_lps = np.asarray([t[0] for t in top], dtype=np.float64)
        top_lps -= float(np.max(top_lps))
        probs = np.exp(top_lps)
        probs /= float(np.sum(probs))
        return [(t[1], t[2]) for t in top], probs, value_f

    @torch.no_grad()
    def top_preview_indices(
        self, obs_1d: np.ndarray, preview_mask: np.ndarray, *, limit: int = 10
    ) -> tuple[list[int], np.ndarray]:
        """Rank legal team-preview indices by policy probability (descending)."""
        x = (
            torch.from_numpy(np.ascontiguousarray(obs_1d, dtype=np.float32))
            .unsqueeze(0)
            .to(self.device)
        )
        enc = self.encode_board(x)
        logits = self.preview_logits(enc)[0].cpu().numpy()
        mask = np.asarray(preview_mask, dtype=bool)
        legal = np.flatnonzero(mask)
        if len(legal) == 0:
            return [], np.empty(0, dtype=np.float64)
        masked = np.where(mask, logits, -1e9)
        shifted = masked - float(np.max(masked[legal]))
        exp_legal = np.exp(shifted[legal])
        probs_legal = exp_legal / float(np.sum(exp_legal))
        order = np.argsort(-probs_legal, kind="stable")[:limit]
        return [int(legal[i]) for i in order], probs_legal[order].astype(np.float64)

    @torch.no_grad()
    def choose_preview_index(self, obs_1d: np.ndarray, preview_mask: np.ndarray) -> int:
        top, _ = self.top_preview_indices(obs_1d, preview_mask, limit=1)
        if not top:
            return 0
        return top[0]


def _infer_v5_dimensions(state: dict[str, torch.Tensor]) -> tuple[int, int, int, dict[str, int]]:
    species_w = state["base.species_emb.weight"]
    moves_w = state["base.move_emb.weight"]
    abilities_w = state["base.ability_emb.weight"]
    items_w = state["base.item_emb.weight"]
    width = int(species_w.shape[1])

    layer_indices = sorted(
        {
            int(k.split(".")[3])
            for k in state
            if k.startswith("base.board.layers.") and k.split(".")[3].isdigit()
        }
    )
    if not layer_indices or layer_indices != list(range(len(layer_indices))):
        raise ValueError(f"invalid V5 transformer layer indices: {layer_indices}")
    layers = len(layer_indices)

    lin1 = state["base.board.layers.0.linear1.weight"]
    if lin1.shape[1] != width or lin1.shape[0] % width != 0:
        raise ValueError(f"unexpected FFN weight shape {tuple(lin1.shape)} for width {width}")
    ffn_mult = int(lin1.shape[0] // width)

    dex_sizes = {
        "species": int(species_w.shape[0]) - 2,
        "moves": int(moves_w.shape[0]) - 2,
        "abilities": int(abilities_w.shape[0]) - 2,
        "items": int(items_w.shape[0]) - 2,
    }
    if any(v <= 0 for v in dex_sizes.values()):
        raise ValueError(f"invalid V5 dex embedding sizes: {dex_sizes}")
    return width, layers, ffn_mult, dex_sizes


def _resolve_v5_metadata(
    ckpt: dict[str, Any], layers: int, path: Path
) -> tuple[str, str, float | None, int | None, str]:
    ver = ckpt.get("rust_policy_version")
    if ver == 5:
        raw_arm = str(ckpt.get("arm", "v5"))
        campaign_arm = "v4" if raw_arm in ("A", "v4") else "v5"
        arm_label = str(ckpt.get("label", raw_arm))
        move_scale = ckpt.get("move_scale")
        games = ckpt.get("games")
        fmt = str(ckpt.get("format_id", "championsvgc"))
        return campaign_arm, arm_label, move_scale, games, fmt

    if "depth" in ckpt and "plan" in ckpt:
        if int(ckpt["depth"]) != layers:
            raise ValueError(
                f"depth checkpoint declares depth={ckpt['depth']} but has {layers} layers: {path}"
            )
        parent = (ckpt.get("plan") or {}).get("parent") or {}
        scales = parent.get("scales") or {}
        move_scale = float(scales.get("C", 0.1))
        history = ckpt.get("history") or []
        games = history[-1].get("games") if history else None
        return "v5", f"C-d{layers}", move_scale, games, "championsvgc"

    if "arm" in ckpt:
        raw_arm = str(ckpt["arm"])
        campaign_arm = "v4" if raw_arm in ("A", "v4") else "v5"
        scales = (ckpt.get("config") or {}).get("scales") or {}
        if raw_arm in scales:
            move_scale = scales[raw_arm]
        elif campaign_arm == "v4":
            move_scale = None
        else:
            move_scale = ckpt.get("move_scale")
        return campaign_arm, raw_arm, move_scale, ckpt.get("games"), "championsvgc"

    raise ValueError(f"unrecognized V5 checkpoint metadata: {path}")


def load_live_rust_policy(
    path: str | Path,
    device: str = "cpu",
    *,
    auto_expand_dex: bool = True,
) -> RustFactoredPolicy | V5LivePolicy:
    """Load either a standard V2–V4 ``RustFactoredPolicy`` or a V5 ``CampaignPolicy``."""
    ckpt_path = Path(path)
    ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
    if not isinstance(ckpt, dict):
        raise ValueError(f"expected dict checkpoint at {ckpt_path}")

    ver = ckpt.get("rust_policy_version")
    if ver in SUPPORTED_RUST_POLICY_VERSIONS:
        return load_rust_policy(ckpt_path, device=device, auto_expand_dex=auto_expand_dex)

    state = ckpt.get("model")
    is_v5 = ver == 5 or (
        isinstance(state, dict) and any(k.startswith("history_proj.") for k in state)
    )
    if not is_v5 or not isinstance(state, dict):
        raise ValueError(f"unsupported rust policy checkpoint version {ver}: {ckpt_path}")

    width, layers, ffn_mult, dex_sizes = _infer_v5_dimensions(state)
    campaign_arm, arm_label, move_scale, games, format_id = _resolve_v5_metadata(
        ckpt, layers, ckpt_path
    )
    # The weights only make sense at the scale they were trained with, so never guess it.
    if campaign_arm == "v5" and move_scale is None:
        raise ValueError(f"V5 checkpoint does not record its history move scale: {ckpt_path}")

    base = RustFactoredPolicy(
        width=width,
        layers=layers,
        format_id=format_id,
        dex_sizes=dex_sizes,
        policy_version=4,
        ffn_mult=ffn_mult,
    )
    model = CampaignPolicy(base, campaign_arm)
    model.load_state_dict(state, strict=True)

    if campaign_arm == "v5" and move_scale is not None and float(move_scale) != 1.0:
        model.history_proj.move_scale = float(move_scale)
        model.history_proj.register_forward_pre_hook(_scale_history_moves)

    if auto_expand_dex:
        try:
            target_dex = champions_dex_sizes(format_id)
        except Exception:
            target_dex = None
        if target_dex is not None and (
            all(
                target_dex[k] >= model.base.dex_sizes[k]
                for k in ("species", "moves", "abilities", "items")
            )
            and any(
                target_dex[k] > model.base.dex_sizes[k]
                for k in ("species", "moves", "abilities", "items")
            )
        ):
            model.base = expand_dex_embeddings(model.base, target_dex_sizes=target_dex)

    model = model.to(device).eval().requires_grad_(False)
    return V5LivePolicy(model, arm_label=arm_label, move_scale=move_scale, games=games)


def clone_context_order(source: ContextOrder) -> ContextOrder:
    """Create an isolated structural copy of ``source`` preserving ``_Stint`` identity."""
    dest = ContextOrder()
    stint_map: dict[_Stint, _Stint] = {}
    attempt_map: dict[int, _Attempt] = {}

    def _clone_attempt(attempt: _Attempt | None) -> _Attempt | None:
        if attempt is None:
            return None
        key = id(attempt)
        cached = attempt_map.get(key)
        if cached is not None:
            return cached
        cloned = _Attempt(
            actor=attempt.actor,
            move=attempt.move,
            targets=set(attempt.targets),
            landed=set(attempt.landed),
            failures=dict(attempt.failures),
            skipped=attempt.skipped,
        )
        attempt_map[key] = cloned
        return cloned

    def _clone_stint(stint: _Stint) -> _Stint:
        cached = stint_map.get(stint)
        if cached is not None:
            return cached
        cloned = _Stint(
            eligible=stint.eligible,
            attempt=_clone_attempt(stint.attempt),
            rank=stint.rank,
        )
        # Insert before recursing into `order` to safely preserve mutual order keys.
        stint_map[stint] = cloned
        cloned.order = {
            (_clone_stint(other), room): val
            for (other, room), val in stint.order.items()
        }
        return cloned

    dest._active = {pos: _clone_stint(stint) for pos, stint in source._active.items()}
    dest._attempt = _clone_attempt(source._attempt)
    dest._turn_actors = [_clone_stint(stint) for stint in source._turn_actors]
    dest._turn_moves = {
        _clone_stint(stint): val for stint, val in source._turn_moves.items()
    }
    dest._field_conditions = set(source._field_conditions)
    dest._room_epoch = source._room_epoch
    dest._weather = source._weather
    dest.weather_elapsed = source.weather_elapsed
    dest._split_remaining = source._split_remaining
    dest._wind = source._wind
    dest._wind_epoch = source._wind_epoch
    dest._at_move = {_clone_stint(stint): epoch for stint, epoch in source._at_move.items()}
    dest._orders = {
        (_clone_stint(p1), _clone_stint(p2), wind, room): val
        for (p1, p2, wind, room), val in source._orders.items()
    }
    return dest


@dataclass
class V5RustWorldRoot(RustWorldRoot):
    """Fog-safe world root that appends live/simulated ``ContextOrder`` history."""

    root_history: ContextOrder = field(default_factory=ContextOrder)
    root_log_len: int = 0

    def encode_obs(self, clone: pikapro.Battle, side_idx: int) -> np.ndarray:
        rich = super().encode_obs(clone, side_idx)
        log = clone.log("spectator")
        if len(log) > self.root_log_len:
            hist = clone_context_order(self.root_history)
            hist.observe(log[self.root_log_len :])
        else:
            hist = self.root_history
        corrected = hist.correct_search_weather(rich)
        return hist.encode(corrected, side_idx)


class V5RustExactMirror(RustExactMirror):
    """Public-state Rust mirror that supplies 1449-float ``ContextOrder`` observations."""

    def __init__(
        self,
        own_packed_team: str,
        config: PolicyConfig | None = None,
        *,
        history_provider: Callable[[str], ContextOrder] | None = None,
    ) -> None:
        super().__init__(own_packed_team, config)
        self._history_provider = history_provider

    def build(
        self, battle, hypothesis: MirrorHypothesis | None = None, *, memory: Any = None
    ) -> V5RustWorldRoot:
        side = mirror_side(battle)
        our_idx = 0 if side == "p1" else 1
        opp_idx = 1 - our_idx
        opp_sets = _opponent_sets(
            battle,
            self.config,
            getattr(hypothesis, "spreads", None),
            getattr(hypothesis, "sets", None),
            getattr(hypothesis, "brought", None),
        )
        opp_packed = _pack_sets(opp_sets)
        teams = (
            [self.own_packed_team, opp_packed]
            if our_idx == 0
            else [opp_packed, self.own_packed_team]
        )
        rust_battle = pikapro.Battle("championsvgc", teams, seed=[1, 2, 3, 4], log=True)
        own_preview = _team_preview_order(self.own_packed_team, battle, self.config)
        rust_battle.submit(our_idx, own_preview)
        rust_battle.submit(opp_idx, "team 1234")
        snap = snapshot_battle(
            battle,
            opponent_mega_unknown=self.config.exact_mirror_opponent_mega,
            champions_pp=self.config.exact_mirror_champions_pp,
        )
        from dataclasses import asdict

        patch_dict = _build_rust_patch_dict(
            battle, asdict(snap), side, hypothesis, memory=memory
        )
        rust_battle.patch_public(patch_dict)
        foe_items, foe_abilities, foe_moves, foe_revealed = _foe_public_knowledge(
            battle, opp_sets, memory=memory
        )
        our_items, our_abilities, our_moves, our_revealed = _our_public_knowledge(
            battle, self.own_packed_team, memory=memory
        )

        battle_tag = getattr(battle, "battle_tag", None)
        if self._history_provider is not None and battle_tag:
            root_history = clone_context_order(self._history_provider(str(battle_tag)))
        else:
            root_history = ContextOrder()
            root_history.observe(rust_battle.log("spectator"))

        return V5RustWorldRoot(
            battle=rust_battle,
            our_side_idx=our_idx,
            opp_side_idx=opp_idx,
            foe_items=foe_items,
            foe_abilities=foe_abilities,
            foe_moves=foe_moves,
            foe_revealed=foe_revealed,
            our_public_items=our_items,
            our_public_abilities=our_abilities,
            our_public_moves=our_moves,
            our_revealed=our_revealed,
            root_history=root_history,
            root_log_len=len(rust_battle.log("spectator")),
        )
