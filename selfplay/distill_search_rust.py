#!/usr/bin/env python
"""Phase D AlphaZero / Expert-Iteration search-to-policy distillation trainer.

Uses our fog-safe Rust 2-turn regularized ``"matrix"`` lookahead search
(`search_public_rust`) and Team Preview search (`search_teampreview_rust`) as
teachers to distill sharper Slot 0 / conditional Slot 1 action distributions,
90-group Team Preview distributions, and calibrated win probabilities back into
a `policy_version=4` `RustFactoredPolicy` (e.g. promoted `v4d`).

Zero hidden opponent information ever touches student inputs (`encode_rich`) or
teacher targets (`RustExactMirror` over `BattleMemory` public state + `set_priors`).

Usage:
    .venv/bin/python selfplay/distill_search_rust.py \
      --init-from runs/rust_v4d_m256_l6_regmd/policy_3000001.pt \
      --team-manifest data/selfplay/v4d_regmd_weighted_manifest.json \
      --use-manifest-weights \
      --holdout-manifest data/selfplay/md_holdout_manifest.json \
      --out runs/rust_v4e_phase_d_distill
"""

from __future__ import annotations

import argparse
import copy
import gc
import json
import math
import random
import sys
import time
from importlib.metadata import version
from pathlib import Path
from typing import Any

import numpy as np
import pikapro
import pikapro.rl as rl
import torch
import torch.nn.functional as F

_PROJECT_ROOT = str(Path(__file__).resolve().parents[1])
if _PROJECT_ROOT not in sys.path:
    sys.path.insert(0, _PROJECT_ROOT)

from selfplay.distill_rust_policy import eval_student_vs_teacher  # noqa: E402
from selfplay.train_rust_vec import (  # noqa: E402
    DEFAULT_HOLDOUT_MANIFEST,
    _align_dex_sizes,
    _select_batch_actions,
    build_optimizer,
    eval_rust_opponents,
    load_teams,
    resolve_device,
    scheduled_lr,
)
from vgc.action_gate import enforce_action_gate_for_cli  # noqa: E402
from vgc.battle_memory import BattleMemory  # noqa: E402
from vgc.battle_state_gate import enforce_battle_state_gate_for_cli  # noqa: E402
from vgc.mechanics_gate import enforce_mechanics_gate_for_cli  # noqa: E402
from vgc.models import PolicyConfig  # noqa: E402
from vgc.rl.env import DirectBattle  # noqa: E402
from vgc.rl.replica_engine import ReplicaRustWorker  # noqa: E402
from vgc.rl.rust_policy import (  # noqa: E402
    RICH_OBS_SIZE,
    RustFactoredPolicy,
    load_rust_policy,
    save_rust_policy,
)
from vgc.rl.rust_search import (  # noqa: E402
    RustExactMirror,
    _base_species_id,
    _choice_str_from_slots,
    _extract_rust_request_meta,
    _factored_mask_for_battle,
    _parse_pikapro_slot,
    _switch_row_maps,
    search_public_rust,
    search_teampreview_rust,
    select_search_action_index,
)

PROJECT = Path(__file__).resolve().parents[1]
DEFAULT_MD_MANIFEST = PROJECT / "data/selfplay/v4d_regmd_weighted_manifest.json"
DEFAULT_MD_HOLDOUT = PROJECT / "data/selfplay/md_holdout_manifest.json"
TRAINER_STATE_FILE = "trainer_state.pt"
MAX_COND_ACTIONS = 8


def _kl_categorical(
    target_p: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Compute per-row `KL(target_p || softmax_masked(student_logits))` over legal actions."""
    has_legal = mask.any(dim=-1)
    safe_mask = mask.clone()
    if not bool(has_legal.all()):
        safe_mask[~has_legal, 0] = True
    s_masked = student_logits.masked_fill(~safe_mask, -1e9)
    s_lp = F.log_softmax(s_masked, dim=-1)
    pos = (target_p > 0.0) & safe_mask
    log_t = torch.where(pos, target_p.clamp_min(1e-12).log(), torch.zeros_like(target_p))
    kl = torch.where(pos, target_p * (log_t - s_lp), torch.zeros_like(target_p)).sum(dim=-1)
    return torch.where(has_legal, kl, torch.zeros_like(kl))


def _kl_logits_masked(
    ref_logits: torch.Tensor, student_logits: torch.Tensor, mask: torch.Tensor
) -> torch.Tensor:
    """Compute per-row `KL(softmax_masked(ref_logits) || softmax_masked(student_logits))`."""
    has_legal = mask.any(dim=-1)
    safe_mask = mask.clone()
    if not bool(has_legal.all()):
        safe_mask[~has_legal, 0] = True
    r_lp = F.log_softmax(ref_logits.masked_fill(~safe_mask, -1e9), dim=-1)
    s_lp = F.log_softmax(student_logits.masked_fill(~safe_mask, -1e9), dim=-1)
    r_p = r_lp.exp()
    kl = torch.where(safe_mask, r_p * (r_lp - s_lp), torch.zeros_like(r_p)).sum(dim=-1)
    return torch.where(has_legal, kl, torch.zeros_like(kl))


def _choice_signature(
    choice_str: str,
    slot_moves: list[list[str]],
    team_species: list[str],
) -> tuple[tuple[Any, ...], tuple[Any, ...]]:
    parts = [p.strip() for p in str(choice_str).split(",")]
    while len(parts) < 2:
        parts.append("pass")
    return (
        _parse_pikapro_slot(parts[0], 0, slot_moves, team_species),
        _parse_pikapro_slot(parts[1], 1, slot_moves, team_species),
    )


def _loose_slot_match(a: tuple[Any, ...], b: tuple[Any, ...]) -> bool:
    if a == b:
        return True
    if a[0] == "switch" and b[0] == "switch":
        return _base_species_id(a[1]) == _base_species_id(b[1])
    if (
        a[0] == "move"
        and b[0] == "move"
        and a[1] == b[1]
        and a[3] == b[3]
        and (a[2] == 0 or b[2] == 0)
    ):
        return True
    return False


def _build_legal_signature_index(
    rust_battle: pikapro.Battle,
    side_idx: int,
) -> tuple[dict[tuple[tuple[Any, ...], tuple[Any, ...]], Any], list[list[str]], list[str]]:
    true_slot_moves, true_team_species = _extract_rust_request_meta(rust_battle.request(side_idx))
    legal_by_sig: dict[tuple[tuple[Any, ...], tuple[Any, ...]], Any] = {}
    for choice in rust_battle.legal_choices(side_idx):
        sig = _choice_signature(str(choice), true_slot_moves, true_team_species)
        legal_by_sig.setdefault(sig, choice)
    return legal_by_sig, true_slot_moves, true_team_species


def translate_search_choice_to_battle(
    choice_str: str,
    rust_battle: pikapro.Battle,
    side_idx: int,
    *,
    root_slot_moves: list[list[str]] | None = None,
    root_team_species: list[str] | None = None,
    true_slot_moves: list[list[str]] | None = None,
    true_team_species: list[str] | None = None,
    legal_by_sig: dict[tuple[tuple[Any, ...], tuple[Any, ...]], Any] | None = None,
) -> Any | None:
    """Resolve a search choice string semantically against ``rust_battle`` legal choices."""
    if legal_by_sig is None or true_slot_moves is None or true_team_species is None:
        idx_map, idx_moves, idx_species = _build_legal_signature_index(rust_battle, side_idx)
        if legal_by_sig is None:
            legal_by_sig = idx_map
        if true_slot_moves is None:
            true_slot_moves = idx_moves
        if true_team_species is None:
            true_team_species = idx_species

    src_moves = root_slot_moves if root_slot_moves is not None else true_slot_moves
    src_species = root_team_species if root_team_species is not None else true_team_species
    target_sig = _choice_signature(choice_str, src_moves, src_species)

    exact = legal_by_sig.get(target_sig)
    if exact is not None:
        return exact

    for legal_sig, choice in legal_by_sig.items():
        if _loose_slot_match(legal_sig[0], target_sig[0]) and _loose_slot_match(
            legal_sig[1], target_sig[1]
        ):
            return choice
    return None


def build_turn_search_target(
    rust_battle: pikapro.Battle,
    side_idx: int,
    obs: np.ndarray,
    fmask: np.ndarray,
    min_sw: int,
    space: pikapro.ActionSpace,
    actions: list[str] | tuple[str, ...],
    probs: list[float] | tuple[float, ...] | np.ndarray,
    value: float,
    *,
    root_slot_moves: list[list[str]] | None = None,
    root_team_species: list[str] | None = None,
    min_mapped_mass: float = 0.5,
    min_target_prob: float = 0.0,
    top_k_actions: int = 0,
) -> dict[str, Any] | None:
    """Convert a search result over Showdown choice strings into factored `(a0, a1|a0)` soft targets."""
    s = space.slot_size
    sw_base = space.switch_base
    pass_idx = space.pass_index
    legal_by_sig, true_slot_moves, true_team_species = _build_legal_signature_index(
        rust_battle, side_idx
    )
    req_to_obs, _ = _switch_row_maps(rust_battle, side_idx, obs)

    def _remap(req_slot: int) -> int:
        if sw_base <= req_slot < pass_idx:
            obs_row = req_to_obs.get(req_slot - sw_base, req_slot - sw_base)
            return sw_base + obs_row
        return req_slot

    total_input_mass = 0.0
    raw_pairs: list[tuple[int, int, float]] = []
    for c_str, p in zip(actions, probs, strict=True):
        pf = float(p)
        if not math.isfinite(pf) or pf <= 0.0:
            continue
        total_input_mass += pf
        choice = translate_search_choice_to_battle(
            str(c_str),
            rust_battle,
            side_idx,
            root_slot_moves=root_slot_moves,
            root_team_species=root_team_species,
            true_slot_moves=true_slot_moves,
            true_team_species=true_team_species,
            legal_by_sig=legal_by_sig,
        )
        if choice is None:
            continue
        slot_acts = getattr(choice, "actions", None)
        if not slot_acts or len(slot_acts) < 2:
            continue
        a0 = _remap(int(space.encode_slot(slot_acts[0])))
        a1 = _remap(int(space.encode_slot(slot_acts[1])))
        if not (0 <= a0 < s and 0 <= a1 < s):
            continue
        if not bool(fmask[a0]):
            continue
        raw_pairs.append((a0, a1, pf))

    if total_input_mass <= 0.0 or not raw_pairs:
        return None

    uniq_a0 = sorted({a0 for a0, _, _ in raw_pairs})
    a0_arr = np.asarray(uniq_a0, dtype=np.int64)
    m1_mat = space.pair_mask(
        np.broadcast_to(fmask[None, :], (len(a0_arr), len(fmask))),
        np.full(len(a0_arr), min_sw, dtype=np.uint8),
        a0_arr,
    )
    m1_by_a0 = {int(a0): m1_mat[idx] for idx, a0 in enumerate(uniq_a0)}

    joint: dict[tuple[int, int], float] = {}
    for a0, a1, pf in raw_pairs:
        if bool(m1_by_a0[a0][a1]):
            joint[(a0, a1)] = joint.get((a0, a1), 0.0) + pf

    pre_prune_total = float(sum(joint.values()))
    if pre_prune_total <= 0.0 or (pre_prune_total / total_input_mass) < min_mapped_mass:
        return None

    # Prune search-solver tail noise (small 1-4% leftovers) while preserving argmax.
    best_pair = max(joint.items(), key=lambda row: row[1])[0]
    if top_k_actions > 0 and len(joint) > top_k_actions:
        top_pairs = sorted(joint.items(), key=lambda row: (-row[1], row[0]))[:top_k_actions]
        joint = dict(top_pairs)
    if min_target_prob > 0.0:
        kept = {
            pair: mass
            for pair, mass in joint.items()
            if (mass / pre_prune_total) >= min_target_prob
        }
        if best_pair not in kept:
            kept[best_pair] = pre_prune_total if best_pair not in joint else joint[best_pair]
        joint = kept

    total = float(sum(joint.values()))
    if total <= 0.0:
        return None

    by_a0: dict[int, list[tuple[int, float]]] = {}
    for (a0, a1), mass in joint.items():
        by_a0.setdefault(a0, []).append((a1, mass / total))

    ordered_a0 = sorted(
        by_a0.items(),
        key=lambda item: sum(p for _, p in item[1]),
        reverse=True,
    )[:MAX_COND_ACTIONS]
    kept_total = float(sum(p for _, lst in ordered_a0 for _, p in lst))
    if kept_total <= 0.0:
        return None

    pi0 = np.zeros(s, dtype=np.float32)
    cond_a0 = np.full(MAX_COND_ACTIONS, -1, dtype=np.int64)
    cond_w = np.zeros(MAX_COND_ACTIONS, dtype=np.float32)
    cond_pi1 = np.zeros((MAX_COND_ACTIONS, s), dtype=np.float32)

    top_pair = (-1, -1)
    top_pair_p = -1.0
    for k, (a0, lst) in enumerate(ordered_a0):
        w_a0 = float(sum(p for _, p in lst)) / kept_total
        pi0[a0] = np.float32(w_a0)
        cond_a0[k] = np.int64(a0)
        cond_w[k] = np.float32(w_a0)
        row_sum = float(sum(p for _, p in lst))
        for a1, p_raw in lst:
            p_cond = (p_raw / row_sum) if row_sum > 0.0 else 0.0
            cond_pi1[k, a1] = np.float32(p_cond)
            p_joint = p_raw / kept_total
            if p_joint > top_pair_p:
                top_pair_p = p_joint
                top_pair = (a0, a1)

    return {
        "obs": np.asarray(obs, dtype=np.float32).copy(),
        "mask": np.asarray(fmask, dtype=bool).copy(),
        "min_switches": np.uint8(min_sw),
        "pi0": pi0,
        "cond_a0": cond_a0,
        "cond_w": cond_w,
        "cond_pi1": cond_pi1,
        "v_search": np.float32(np.clip(float(value), -1.0, 1.0)),
        "z_outcome": np.float32(0.0),
        "top_a0": np.int64(top_pair[0]),
        "top_a1": np.int64(top_pair[1]),
    }


def build_preview_search_target(
    obs: np.ndarray,
    preview_mask: np.ndarray,
    all_candidates: list[dict[str, Any]],
    preview_group_ids: np.ndarray,
    *,
    temperature: float = 0.08,
    min_preview_prob: float = 0.0,
    top_k_preview: int = 0,
) -> dict[str, Any] | None:
    """Convert `search_teampreview_rust` `all_candidates` into a 90-group-symmetric `pi_pv` target."""
    pv_mask = np.asarray(preview_mask, dtype=bool)
    n_pv = len(pv_mask)
    best_by_group: dict[int, tuple[float, float]] = {}

    for row in all_candidates:
        pv_idx = row.get("pv_idx")
        score = row.get("score")
        expected = row.get("expected", 0.0)
        if pv_idx is None or score is None:
            continue
        idx = int(pv_idx)
        sc = float(score)
        ex = float(expected) if expected is not None else 0.0
        if not (0 <= idx < n_pv) or not pv_mask[idx] or not math.isfinite(sc):
            continue
        if not math.isfinite(ex):
            ex = 0.0
        gid = int(preview_group_ids[idx])
        prev = best_by_group.get(gid)
        if prev is None or sc > prev[0]:
            best_by_group[gid] = (sc, ex)

    if len(best_by_group) < 2:
        return None

    gids = list(best_by_group.keys())
    scores = np.asarray([best_by_group[g][0] for g in gids], dtype=np.float64)
    expecteds = np.asarray([best_by_group[g][1] for g in gids], dtype=np.float64)
    temp = max(float(temperature), 1e-4)
    scaled = (scores - float(scores.max())) / temp
    probs_g = np.exp(scaled)
    probs_g /= float(probs_g.sum())

    best_g = gids[int(np.argmax(probs_g))]
    v_search = float(np.clip(float(np.sum(probs_g * expecteds)), -1.0, 1.0))

    group_probs = list(zip(gids, probs_g.tolist(), strict=True))
    if top_k_preview > 0 and len(group_probs) > top_k_preview:
        group_probs = sorted(group_probs, key=lambda row: (-row[1], row[0]))[:top_k_preview]
    if min_preview_prob > 0.0:
        kept_pv = [(gid, pg) for gid, pg in group_probs if pg >= min_preview_prob]
        if all(gid != best_g for gid, _pg in kept_pv):
            best_p = float(probs_g[gids.index(best_g)])
            kept_pv.append((best_g, best_p))
        group_probs = kept_pv

    pi_pv = np.zeros(n_pv, dtype=np.float32)
    for gid, pg in group_probs:
        members = np.flatnonzero(pv_mask & (preview_group_ids == gid))
        if len(members) > 0:
            pi_pv[members] = np.float32(pg / len(members))

    total_pv = float(pi_pv.sum())
    if total_pv <= 0.0:
        return None
    pi_pv = (pi_pv / np.float32(total_pv)).astype(np.float32)

    return {
        "obs": np.asarray(obs, dtype=np.float32).copy(),
        "pv_mask": pv_mask.copy(),
        "pi_pv": pi_pv,
        "v_search": np.float32(v_search),
        "z_outcome": np.float32(0.0),
        "top_group": np.int64(best_g),
    }


def empty_turn_wave(slot_size: int, mask_width: int) -> dict[str, np.ndarray]:
    return {
        "obs": np.empty((0, RICH_OBS_SIZE), dtype=np.float32),
        "mask": np.empty((0, mask_width), dtype=bool),
        "min_switches": np.empty(0, dtype=np.uint8),
        "pi0": np.empty((0, slot_size), dtype=np.float32),
        "cond_a0": np.empty((0, MAX_COND_ACTIONS), dtype=np.int64),
        "cond_w": np.empty((0, MAX_COND_ACTIONS), dtype=np.float32),
        "cond_pi1": np.empty((0, MAX_COND_ACTIONS, slot_size), dtype=np.float32),
        "v_search": np.empty(0, dtype=np.float32),
        "z_outcome": np.empty(0, dtype=np.float32),
        "top_a0": np.empty(0, dtype=np.int64),
        "top_a1": np.empty(0, dtype=np.int64),
    }


def empty_preview_wave(preview_size: int) -> dict[str, np.ndarray]:
    return {
        "obs": np.empty((0, RICH_OBS_SIZE), dtype=np.float32),
        "pv_mask": np.empty((0, preview_size), dtype=bool),
        "pi_pv": np.empty((0, preview_size), dtype=np.float32),
        "v_search": np.empty(0, dtype=np.float32),
        "z_outcome": np.empty(0, dtype=np.float32),
        "top_group": np.empty(0, dtype=np.int64),
    }


def pack_wave_records(
    records: list[dict[str, Any]], empty_fn, *empty_args: int
) -> dict[str, np.ndarray]:
    if not records:
        return empty_fn(*empty_args)
    keys = records[0].keys()
    return {k: np.stack([r[k] for r in records], axis=0) for k in keys}


def concat_wave_dicts(
    dicts: list[dict[str, np.ndarray]], empty_fn, *empty_args: int
) -> dict[str, np.ndarray]:
    nonempty = [d for d in dicts if len(d["obs"]) > 0]
    if not nonempty:
        return empty_fn(*empty_args)
    if len(nonempty) == 1:
        return nonempty[0]
    return {k: np.concatenate([d[k] for d in nonempty], axis=0) for k in nonempty[0]}


def save_wave_npz(
    path: Path, turn_data: dict[str, np.ndarray], preview_data: dict[str, np.ndarray]
) -> Path:
    payload: dict[str, np.ndarray] = {}
    for k, v in turn_data.items():
        payload[f"turn__{k}"] = v
    for k, v in preview_data.items():
        payload[f"preview__{k}"] = v
    tmp = path.with_suffix(".tmp.npz")
    np.savez(tmp, **payload)
    tmp.replace(path)
    return path


def load_wave_npz(path: Path) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    turn_data: dict[str, np.ndarray] = {}
    preview_data: dict[str, np.ndarray] = {}
    with np.load(path, allow_pickle=False) as z:
        for k in z.files:
            if k.startswith("turn__"):
                turn_data[k[len("turn__") :]] = z[k]
            elif k.startswith("preview__"):
                preview_data[k[len("preview__") :]] = z[k]
    return turn_data, preview_data


def _pick_raw_neural_choice(
    rust_b: pikapro.Battle,
    side_idx: int,
    policy: RustFactoredPolicy,
    space: pikapro.ActionSpace,
) -> str:
    obs = rust_b.encode_rich(side_idx)
    fmask, min_sw, obs_to_req = _factored_mask_for_battle(rust_b, side_idx, space, obs)
    a0, a1, _, _, _ = _select_batch_actions(
        policy,
        space,
        obs[None, :],
        fmask[None, :],
        np.asarray([min_sw], dtype=np.uint8),
        deterministic=False,
    )
    legal = [str(c) for c in rust_b.legal_choices(side_idx)]
    i0, i1 = int(a0[0]), int(a1[0])
    if i0 >= 0 and i1 >= 0:
        cstr = _choice_str_from_slots(i0, i1, space, obs_to_req)
        if cstr in legal:
            return cstr
    return legal[0]


def collect_search_wave(
    policy: RustFactoredPolicy,
    raw_opponent_policy: RustFactoredPolicy,
    train_teams: list[str],
    space: pikapro.ActionSpace,
    rng: random.Random,
    *,
    games: int,
    raw_opponent_fraction: float,
    worlds: int,
    actions: int,
    seeds: int,
    iterations: int,
    rollout_turns: int,
    second_turn_branch: int,
    worst_case_weight: float,
    prior_bonus: float,
    min_prior_prob: float,
    use_preview_search: bool,
    preview_candidates: int,
    preview_worlds: int,
    preview_seeds: int,
    preview_rollout_turns: int,
    preview_temp: float,
    min_target_prob: float = 0.0,
    top_k_actions: int = 0,
    min_preview_prob: float = 0.0,
    top_k_preview: int = 0,
    progress_every: int = 0,
    seed_base: int = 1,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray], dict[str, float]]:
    """Play self-play search games and return packed `(turn_data, preview_data, stats)`."""
    policy.eval()
    raw_opponent_policy.eval()
    np_rng = np.random.default_rng(seed_base)
    pv_group_ids = policy.preview_group_ids.cpu().numpy()
    orders_table = policy.preview_orders.cpu().numpy()
    pv_mask_all = np.ones(space.preview_size, dtype=bool)
    mask_width = 2 * space.slot_size + space.preview_size
    cfg = PolicyConfig(exact_search_total_hypotheses=worlds)

    turn_records: list[dict[str, Any]] = []
    preview_records: list[dict[str, Any]] = []
    n_draws = 0
    total_turns = 0
    overturned_pv = 0
    total_pv_decisions = 0
    dropped_mismatched_turns = 0
    search_latencies: list[float] = []

    with ReplicaRustWorker() as worker:
        for gi in range(games):
            t1, t2 = rng.sample(train_teams, 2)
            bseed = [int(np_rng.integers(1, 60000)) for _ in range(4)]
            gid = f"pd-{seed_base}-{gi}"
            db = DirectBattle.start(worker, gid, t1, t2, seed=bseed)
            mem = {"p1": BattleMemory(gid), "p2": BattleMemory(gid)}
            mem["p1"].our_role = "p1"
            mem["p2"].our_role = "p2"
            teams = {"p1": t1, "p2": t2}

            raw_seat: int | None = None
            if rng.random() < raw_opponent_fraction:
                raw_seat = int(np_rng.integers(0, 2))
            search_seats = [s for s in (0, 1) if s != raw_seat]

            mirrors = {
                s_name: RustExactMirror(teams[s_name], cfg)
                for s_name, s_idx in (("p1", 0), ("p2", 1))
                if s_idx in search_seats
            }

            def _sync() -> None:
                for s_name in ("p1", "p2"):
                    lines = db.last_lines.get(s_name) or []
                    mem[s_name].observe_protocol([line.split("|") for line in lines if line])
                    setattr(db.battles[s_name], "_vgc_battle_memory", mem[s_name])

            _sync()
            rust_b = worker._games[gid].battle
            game_turns: dict[int, list[dict[str, Any]]] = {0: [], 1: []}
            game_previews: dict[int, list[dict[str, Any]]] = {0: [], 1: []}

            # Team Preview
            pv_cmds: dict[str, str] = {}
            for s_idx, s_name in enumerate(("p1", "p2")):
                obs = rust_b.encode_rich(s_idx)
                if s_idx == raw_seat:
                    pv_idx = raw_opponent_policy.choose_preview_index(obs, pv_mask_all)
                    row = orders_table[pv_idx]
                    pv_cmds[s_name] = "team " + "".join(str(int(k) + 1) for k in row)
                elif use_preview_search:
                    cmd, audit = search_teampreview_rust(
                        db.battles[s_name],
                        teams[s_name],
                        policy,
                        obs,
                        pv_mask_all,
                        candidates=preview_candidates,
                        worlds=preview_worlds,
                        seeds=preview_seeds,
                        rollout_turns=preview_rollout_turns,
                        seed=int(np_rng.integers(0, 2**31)),
                    )
                    pv_cmds[s_name] = cmd.lstrip("/")
                    total_pv_decisions += 1
                    if audit.get("overturned"):
                        overturned_pv += 1
                    rec = build_preview_search_target(
                        obs,
                        pv_mask_all,
                        audit.get("all_candidates") or [],
                        pv_group_ids,
                        temperature=preview_temp,
                        min_preview_prob=min_preview_prob,
                        top_k_preview=top_k_preview,
                    )
                    if rec is not None:
                        game_previews[s_idx].append(rec)
                else:
                    pv_idx = policy.choose_preview_index(obs, pv_mask_all)
                    row = orders_table[pv_idx]
                    pv_cmds[s_name] = "team " + "".join(str(int(k) + 1) for k in row)

            db.step(pv_cmds)
            _sync()

            # Main Battle Loop
            for _ in range(100):
                if rust_b.over or db.ended:
                    break
                choices: dict[str, str] = {}
                for s_idx, s_name in enumerate(("p1", "p2")):
                    if rust_b.request_kind(s_idx) == "wait":
                        continue
                    legal = [str(c) for c in rust_b.legal_choices(s_idx)]
                    if len(legal) <= 1:
                        if legal:
                            choices[s_name] = legal[0]
                        continue
                    if s_idx == raw_seat:
                        choices[s_name] = _pick_raw_neural_choice(
                            rust_b, s_idx, raw_opponent_policy, space
                        )
                        continue

                    obs = rust_b.encode_rich(s_idx)
                    fmask, min_sw, _ = _factored_mask_for_battle(rust_b, s_idx, space, obs)
                    t0 = time.monotonic()
                    res, audit = search_public_rust(
                        db.battles[s_name],
                        teams[s_name],
                        policy,
                        worlds=worlds,
                        actions=actions,
                        seeds=seeds,
                        iterations=iterations,
                        seed=int(np_rng.integers(0, 2**31)),
                        mirror=mirrors[s_name],
                        memory=mem[s_name],
                        worst_case_weight=worst_case_weight,
                        min_prior_prob=min_prior_prob,
                        prior_bonus=prior_bonus,
                        rollout_turns=rollout_turns,
                        second_turn_branch=second_turn_branch,
                    )
                    search_latencies.append(time.monotonic() - t0)
                    root_moves = audit.get("root_slot_moves")
                    root_species = audit.get("root_team_species")
                    rec = build_turn_search_target(
                        rust_b,
                        s_idx,
                        obs,
                        fmask,
                        min_sw,
                        space,
                        res.actions,
                        res.probabilities,
                        res.value,
                        root_slot_moves=root_moves,
                        root_team_species=root_species,
                        min_target_prob=min_target_prob,
                        top_k_actions=top_k_actions,
                    )
                    if rec is not None:
                        game_turns[s_idx].append(rec)
                    else:
                        dropped_mismatched_turns += 1

                    sel = select_search_action_index(res, np_rng)
                    legal_by_sig, true_moves, true_species = _build_legal_signature_index(
                        rust_b, s_idx
                    )
                    wire: str | None = None
                    cand_order = [sel] + [
                        idx for idx in range(len(res.actions)) if idx != sel
                    ]
                    for cand_idx in cand_order:
                        if cand_idx < len(res.actions):
                            matched = translate_search_choice_to_battle(
                                res.actions[cand_idx],
                                rust_b,
                                s_idx,
                                root_slot_moves=root_moves,
                                root_team_species=root_species,
                                true_slot_moves=true_moves,
                                true_team_species=true_species,
                                legal_by_sig=legal_by_sig,
                            )
                            if matched is not None:
                                wire = str(matched)
                                break
                    choices[s_name] = wire if wire is not None else legal[0]

                if not choices:
                    break
                db.step(choices)
                _sync()

            winner = rust_b.winner
            if winner is None:
                n_draws += 1
            total_turns += int(rust_b.turn)
            db.close()

            for s_idx in search_seats:
                z = 0.0 if winner is None else (1.0 if winner == s_idx else -1.0)
                zf = np.float32(z)
                for rec in game_turns[s_idx]:
                    rec["z_outcome"] = zf
                    turn_records.append(rec)
                for rec in game_previews[s_idx]:
                    rec["z_outcome"] = zf
                    preview_records.append(rec)

            if progress_every > 0 and (gi + 1) % progress_every == 0:
                mean_lat = float(np.mean(search_latencies)) if search_latencies else 0.0
                print(
                    json.dumps(
                        {
                            "event": "collect_progress",
                            "games_done": gi + 1,
                            "games_target": games,
                            "turn_records": len(turn_records),
                            "preview_records": len(preview_records),
                            "mean_search_s": round(mean_lat, 3),
                        }
                    ),
                    flush=True,
                )

    turn_data = pack_wave_records(turn_records, empty_turn_wave, space.slot_size, mask_width)
    preview_data = pack_wave_records(preview_records, empty_preview_wave, space.preview_size)
    stats = {
        "collected_games": float(games),
        "turn_records": float(len(turn_records)),
        "preview_records": float(len(preview_records)),
        "mean_turns": round(total_turns / max(games, 1), 2),
        "draw_rate": round(n_draws / max(games, 1), 4),
        "pv_overturn_rate": round(overturned_pv / max(total_pv_decisions, 1), 4),
        "dropped_mismatched_turns": float(dropped_mismatched_turns),
        "mean_search_s": round(
            float(np.mean(search_latencies)) if search_latencies else 0.0, 4
        ),
    }
    return turn_data, preview_data, stats


def train_search_distill_wave(
    student: RustFactoredPolicy,
    ref_policy: RustFactoredPolicy,
    optimizer: torch.optim.Optimizer,
    space: pikapro.ActionSpace,
    turn_data: dict[str, np.ndarray],
    preview_data: dict[str, np.ndarray],
    rng: random.Random,
    *,
    epochs: int,
    batch_size: int,
    value_weight: float,
    value_search_blend: float,
    preview_loss_weight: float,
    ref_kl_coef: float,
    target_kl: float,
    max_grad_norm: float,
    disagreement_alpha: float = 0.0,
    max_sample_weight: float = 4.0,
    value_ref_coef: float = 0.0,
    freeze_value_head: bool = False,
) -> dict[str, float]:
    """Distill search targets `(turn_data, preview_data)` into `student` with KL anchor & guard."""
    dev = student.device
    s = student.slot_size
    n_turn = len(turn_data["obs"])
    n_pv = len(preview_data["obs"])
    if n_turn == 0 and n_pv == 0:
        return {"updates": 0.0, "kl_stopped": 0.0}

    if freeze_value_head:
        for p in student.value_head.parameters():
            p.requires_grad_(False)

    ref_policy.eval()
    old_policy = copy.deepcopy(student).to(dev).eval()
    for p in old_policy.parameters():
        p.requires_grad_(False)

    t_obs_t = torch.from_numpy(turn_data["obs"]).to(dev) if n_turn > 0 else None
    t_mask_np = turn_data["mask"]
    t_ms_np = turn_data["min_switches"]
    t_mask0_t = torch.from_numpy(turn_data["mask"][:, :s]).to(dev) if n_turn > 0 else None
    t_pi0_t = torch.from_numpy(turn_data["pi0"]).to(dev) if n_turn > 0 else None
    t_cond_a0_np = turn_data["cond_a0"]
    t_cond_w_np = turn_data["cond_w"]
    t_cond_pi1_np = turn_data["cond_pi1"]
    t_vs_t = torch.from_numpy(turn_data["v_search"]).to(dev) if n_turn > 0 else None
    t_z_t = torch.from_numpy(turn_data["z_outcome"]).to(dev) if n_turn > 0 else None
    t_top0_t = torch.from_numpy(turn_data["top_a0"]).to(dev) if n_turn > 0 else None
    t_top1_t = torch.from_numpy(turn_data["top_a1"]).to(dev) if n_turn > 0 else None

    p_obs_t = torch.from_numpy(preview_data["obs"]).to(dev) if n_pv > 0 else None
    p_mask_t = torch.from_numpy(preview_data["pv_mask"]).to(dev) if n_pv > 0 else None
    p_pi_t = torch.from_numpy(preview_data["pi_pv"]).to(dev) if n_pv > 0 else None
    p_vs_t = torch.from_numpy(preview_data["v_search"]).to(dev) if n_pv > 0 else None
    p_z_t = torch.from_numpy(preview_data["z_outcome"]).to(dev) if n_pv > 0 else None
    p_topg_t = torch.from_numpy(preview_data["top_group"]).to(dev) if n_pv > 0 else None

    pv_micro = 64 if dev.type == "mps" else batch_size

    loss_sum = 0.0
    turn_kl_sum = 0.0
    pv_kl_sum = 0.0
    ref_kl_sum = 0.0
    old_kl_sum = 0.0
    val_bce_sum = 0.0
    val_ref_bce_sum = 0.0
    val_mae_sum = 0.0
    disagreement_kl_sum = 0.0
    s0_agree_sum = 0.0
    joint_agree_sum = 0.0
    pv_agree_sum = 0.0
    turn_updates = 0
    pv_updates = 0
    updates = 0
    epochs_run = 0
    kl_stopped = False

    student.train()
    try:
        for _epoch in range(epochs):
            minibatches: list[tuple[bool, list[int]]] = []
            for is_pv, count in ((False, n_turn), (True, n_pv)):
                if count == 0:
                    continue
                idxs = list(range(count))
                rng.shuffle(idxs)
                chunks = [
                    idxs[st : st + batch_size]
                    for st in range(0, len(idxs), batch_size)
                    if idxs[st : st + batch_size]
                ]
                if len(chunks) >= 2 and len(chunks[-1]) < batch_size // 2:
                    chunks[-2].extend(chunks.pop())
                for chunk in chunks:
                    minibatches.append((is_pv, chunk))
            rng.shuffle(minibatches)

            epoch_old_kl = 0.0
            epoch_updates = 0

            for is_pv, rows in minibatches:
                optimizer.zero_grad(set_to_none=True)
                bsz = len(rows)

                if is_pv:
                    assert (
                        p_obs_t is not None
                        and p_mask_t is not None
                        and p_pi_t is not None
                        and p_vs_t is not None
                        and p_z_t is not None
                        and p_topg_t is not None
                    )
                    mb_loss = mb_kl = mb_ref = mb_old = mb_vbce = mb_vref = mb_vmae = mb_ag = mb_dis = 0.0
                    for sub_start in range(0, bsz, pv_micro):
                        sub = rows[sub_start : sub_start + pv_micro]
                        w = len(sub) / bsz
                        idx_t = torch.tensor(sub, dtype=torch.long, device=dev)
                        xb = p_obs_t[idx_t]
                        pvm = p_mask_t[idx_t]
                        tgt_p = p_pi_t[idx_t]
                        with torch.no_grad():
                            r_enc = ref_policy.encode_board(xb)
                            r_pvl = ref_policy.preview_logits(r_enc)
                            _, r_vlog = ref_policy.value_from_context(r_enc.context)
                            o_enc = old_policy.encode_board(xb)
                            o_pvl = old_policy.preview_logits(o_enc)
                            dis_pv = _kl_categorical(tgt_p, r_pvl, pvm)
                            if disagreement_alpha > 0.0:
                                sw_pv = (1.0 + disagreement_alpha * dis_pv).clamp(1.0, max_sample_weight)
                                sw_pv = sw_pv / sw_pv.mean().clamp_min(1e-8)
                            else:
                                sw_pv = torch.ones_like(dis_pv)

                        s_enc = student.encode_board(xb)
                        s_val, s_vlog = student.value_from_context(s_enc.context)
                        s_pvl = student.preview_logits(s_enc)

                        kl_pv = (_kl_categorical(tgt_p, s_pvl, pvm) * sw_pv).mean()
                        ref_kl = _kl_logits_masked(r_pvl, s_pvl, pvm).mean()
                        with torch.no_grad():
                            old_kl = _kl_logits_masked(o_pvl, s_pvl, pvm).mean()
                            s_g = student.preview_group_ids[
                                s_pvl.masked_fill(~pvm, -1e9).argmax(dim=-1)
                            ]
                            mb_ag += float((s_g == p_topg_t[idx_t]).float().mean().item()) * w
                            mb_vmae += float((s_val - p_vs_t[idx_t]).abs().mean().item()) * w
                            mb_dis += float(dis_pv.mean().item()) * w

                        y_v = (
                            value_search_blend * (p_vs_t[idx_t] + 1.0) * 0.5
                            + (1.0 - value_search_blend) * (p_z_t[idx_t] + 1.0) * 0.5
                        ).clamp(0.0, 1.0)
                        vbce = F.binary_cross_entropy_with_logits(s_vlog, y_v)
                        vref = (
                            F.binary_cross_entropy_with_logits(s_vlog, torch.sigmoid(r_vlog))
                            if value_ref_coef > 0.0
                            else torch.zeros((), device=dev)
                        )
                        loss = (
                            preview_loss_weight * (kl_pv + ref_kl_coef * ref_kl)
                            + value_weight * vbce
                            + value_ref_coef * vref
                        )
                        if not torch.isfinite(loss):
                            raise RuntimeError("Phase D preview loss was not finite")
                        (loss * w).backward()

                        mb_loss += float(loss.detach().item()) * w
                        mb_kl += float(kl_pv.detach().item()) * w
                        mb_ref += float(ref_kl.detach().item()) * w
                        mb_old += float(old_kl.item()) * w
                        mb_vbce += float(vbce.detach().item()) * w
                        mb_vref += float(vref.detach().item()) * w

                    torch.nn.utils.clip_grad_norm_(
                        student.parameters(), max_grad_norm, error_if_nonfinite=True
                    )
                    optimizer.step()
                    updates += 1
                    pv_updates += 1
                    epoch_updates += 1
                    loss_sum += mb_loss
                    pv_kl_sum += mb_kl
                    ref_kl_sum += mb_ref
                    old_kl_sum += mb_old
                    epoch_old_kl += mb_old
                    val_bce_sum += mb_vbce
                    val_ref_bce_sum += mb_vref
                    val_mae_sum += mb_vmae
                    pv_agree_sum += mb_ag
                    disagreement_kl_sum += mb_dis
                else:
                    assert (
                        t_obs_t is not None
                        and t_mask0_t is not None
                        and t_pi0_t is not None
                        and t_vs_t is not None
                        and t_z_t is not None
                        and t_top0_t is not None
                        and t_top1_t is not None
                    )
                    rows_np = np.asarray(rows, dtype=np.int64)
                    idx_t = torch.from_numpy(rows_np).to(dev)
                    xb = t_obs_t[idx_t]
                    m0 = t_mask0_t[idx_t]
                    pi0 = t_pi0_t[idx_t]

                    # Gather active `(local_row, global_row, a0, weight, pi1)` entries for Slot 1.
                    cw_slice = t_cond_w_np[rows_np]
                    loc_i, slot_k = np.nonzero(cw_slice > 0.0)
                    has_cond = len(loc_i) > 0
                    if has_cond:
                        glob_i = rows_np[loc_i]
                        sub_a0_np = t_cond_a0_np[glob_i, slot_k]
                        sub_w_np = cw_slice[loc_i, slot_k]
                        sub_pi1_np = t_cond_pi1_np[glob_i, slot_k]
                        sub_m1_np = space.pair_mask(
                            t_mask_np[glob_i], t_ms_np[glob_i], sub_a0_np
                        )
                        loc_t = torch.from_numpy(loc_i.astype(np.int64)).to(dev)
                        sub_a0_t = torch.from_numpy(sub_a0_np.astype(np.int64)).to(dev)
                        sub_w_t = torch.from_numpy(sub_w_np.astype(np.float32)).to(dev)
                        sub_pi1_t = torch.from_numpy(sub_pi1_np.astype(np.float32)).to(dev)
                        sub_m1_t = torch.from_numpy(sub_m1_np).to(dev)

                    with torch.no_grad():
                        r_enc = ref_policy.encode_board(xb)
                        r_l0 = ref_policy.slot0_logits(r_enc)
                        _, r_vlog = ref_policy.value_from_context(r_enc.context)
                        o_enc = old_policy.encode_board(xb)
                        o_l0 = old_policy.slot0_logits(o_enc)
                        dis_turn = _kl_categorical(pi0, r_l0, m0)
                        if has_cond:
                            r_l1 = ref_policy.slot1_logits(r_enc.index(loc_t), sub_a0_t)
                            o_l1 = old_policy.slot1_logits(o_enc.index(loc_t), sub_a0_t)
                            r_dis1 = _kl_categorical(sub_pi1_t, r_l1, sub_m1_t) * sub_w_t
                            dis_turn = dis_turn.clone()
                            dis_turn.scatter_add_(0, loc_t, r_dis1)
                        if disagreement_alpha > 0.0:
                            sw = (1.0 + disagreement_alpha * dis_turn).clamp(1.0, max_sample_weight)
                            sw = sw / sw.mean().clamp_min(1e-8)
                        else:
                            sw = torch.ones_like(dis_turn)

                    s_enc = student.encode_board(xb)
                    s_val, s_vlog = student.value_from_context(s_enc.context)
                    s_l0 = student.slot0_logits(s_enc)

                    kl0 = (_kl_categorical(pi0, s_l0, m0) * sw).mean()
                    ref_kl0 = _kl_logits_masked(r_l0, s_l0, m0).mean()
                    with torch.no_grad():
                        old_kl0 = _kl_logits_masked(o_l0, s_l0, m0).mean()

                    if has_cond:
                        s_l1 = student.slot1_logits(s_enc.index(loc_t), sub_a0_t)
                        kl1 = (
                            _kl_categorical(sub_pi1_t, s_l1, sub_m1_t) * sub_w_t * sw[loc_t]
                        ).sum() / bsz
                        ref_kl1 = (
                            _kl_logits_masked(r_l1, s_l1, sub_m1_t) * sub_w_t
                        ).sum() / bsz
                        with torch.no_grad():
                            old_kl1 = (
                                _kl_logits_masked(o_l1, s_l1, sub_m1_t) * sub_w_t
                            ).sum() / bsz
                    else:
                        kl1 = torch.zeros((), device=dev)
                        ref_kl1 = torch.zeros((), device=dev)
                        old_kl1 = torch.zeros((), device=dev)

                    turn_kl = kl0 + kl1
                    ref_kl = ref_kl0 + ref_kl1
                    old_kl = old_kl0 + old_kl1

                    y_v = (
                        value_search_blend * (t_vs_t[idx_t] + 1.0) * 0.5
                        + (1.0 - value_search_blend) * (t_z_t[idx_t] + 1.0) * 0.5
                    ).clamp(0.0, 1.0)
                    vbce = F.binary_cross_entropy_with_logits(s_vlog, y_v)
                    vref = (
                        F.binary_cross_entropy_with_logits(s_vlog, torch.sigmoid(r_vlog))
                        if value_ref_coef > 0.0
                        else torch.zeros((), device=dev)
                    )
                    loss = turn_kl + ref_kl_coef * ref_kl + value_weight * vbce + value_ref_coef * vref
                    if not torch.isfinite(loss):
                        raise RuntimeError("Phase D turn loss was not finite")
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(
                        student.parameters(), max_grad_norm, error_if_nonfinite=True
                    )
                    optimizer.step()

                    with torch.no_grad():
                        top0_pred = s_l0.masked_fill(~m0, -1e9).argmax(dim=-1)
                        s0_agree_sum += float((top0_pred == t_top0_t[idx_t]).float().mean().item())
                        # Check Slot 1 agreement conditioned on target top_a0.
                        a0_tgt = t_top0_t[idx_t]
                        a0_tgt_np = a0_tgt.cpu().numpy()
                        m1_top_np = space.pair_mask(
                            t_mask_np[rows_np], t_ms_np[rows_np], a0_tgt_np
                        )
                        m1_top_t = torch.from_numpy(m1_top_np).to(dev)
                        l1_top = student.slot1_logits(s_enc, a0_tgt).masked_fill(~m1_top_t, -1e9)
                        top1_pred = l1_top.argmax(dim=-1)
                        joint_match = (top0_pred == a0_tgt) & (top1_pred == t_top1_t[idx_t])
                        joint_agree_sum += float(joint_match.float().mean().item())
                        val_mae_sum += float((s_val - t_vs_t[idx_t]).abs().mean().item())

                    updates += 1
                    turn_updates += 1
                    epoch_updates += 1
                    loss_sum += float(loss.detach().item())
                    turn_kl_sum += float(turn_kl.detach().item())
                    ref_kl_sum += float(ref_kl.detach().item())
                    old_kl_sum += float(old_kl.item())
                    epoch_old_kl += float(old_kl.item())
                    val_bce_sum += float(vbce.detach().item())
                    val_ref_bce_sum += float(vref.detach().item())
                    disagreement_kl_sum += float(dis_turn.mean().item())

                if target_kl > 0.0 and epoch_updates > 0 and (epoch_old_kl / epoch_updates) > 1.5 * target_kl:
                    kl_stopped = True
                    break

            epochs_run += 1
            if kl_stopped:
                break
            if target_kl > 0.0 and epoch_updates > 0 and (epoch_old_kl / epoch_updates) > target_kl:
                kl_stopped = True
                break
    finally:
        student.eval()
        del old_policy
        del t_obs_t, t_mask0_t, t_pi0_t, t_vs_t, t_z_t, t_top0_t, t_top1_t
        del p_obs_t, p_mask_t, p_pi_t, p_vs_t, p_z_t, p_topg_t
        if dev.type == "mps" and hasattr(torch, "mps"):
            torch.mps.synchronize()
            gc.collect()
            torch.mps.empty_cache()

    return {
        "loss": round(loss_sum / max(updates, 1), 5),
        "turn_kl": round(turn_kl_sum / max(turn_updates, 1), 5),
        "preview_kl": round(pv_kl_sum / max(pv_updates, 1), 5),
        "ref_kl": round(ref_kl_sum / max(updates, 1), 5),
        "old_kl": round(old_kl_sum / max(updates, 1), 5),
        "value_bce": round(val_bce_sum / max(updates, 1), 5),
        "value_ref_bce": round(val_ref_bce_sum / max(updates, 1), 5),
        "value_mae_vs_search": round(val_mae_sum / max(updates, 1), 5),
        "mean_disagreement_kl": round(disagreement_kl_sum / max(updates, 1), 5),
        "slot0_top1_agree": round(s0_agree_sum / max(turn_updates, 1), 4),
        "joint_top1_agree": round(joint_agree_sum / max(turn_updates, 1), 4),
        "preview_top1_agree": round(pv_agree_sum / max(pv_updates, 1), 4),
        "epochs_run": float(epochs_run),
        "kl_stopped": float(1 if kl_stopped else 0),
        "updates": float(updates),
    }


def _save_state(
    out: Path,
    *,
    student: RustFactoredPolicy,
    optimizer: torch.optim.Optimizer,
    wave_idx: int,
    total_games: int,
    total_turn_decisions: int,
    total_preview_decisions: int,
    best_vs_ref: float,
    rng: random.Random,
    wave_files: list[str],
    ref_checkpoint: str,
    wandb_run_id: str | None,
) -> Path:
    path = out / TRAINER_STATE_FILE
    tmp = path.with_suffix(".tmp")
    payload = {
        "wave_idx": wave_idx,
        "total_games": total_games,
        "total_turn_decisions": total_turn_decisions,
        "total_preview_decisions": total_preview_decisions,
        "best_vs_ref": best_vs_ref,
        "ref_checkpoint": ref_checkpoint,
        "wave_files": wave_files,
        "model": {k: v.detach().cpu() for k, v in student.state_dict().items()},
        "optimizer": optimizer.state_dict(),
        "rng_state": rng.getstate(),
        "torch_rng_state": torch.get_rng_state(),
        "wandb_run_id": wandb_run_id,
    }
    torch.save(payload, tmp)
    tmp.replace(path)
    return path


def run_distillation(args: argparse.Namespace) -> Path:
    enforce_mechanics_gate_for_cli("Phase D search distillation")
    enforce_battle_state_gate_for_cli("Phase D search distillation")
    enforce_action_gate_for_cli("Phase D search distillation")

    device = resolve_device(args.device)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out: Path = args.out
    out.mkdir(parents=True, exist_ok=True)
    waves_dir = out / "waves"
    waves_dir.mkdir(parents=True, exist_ok=True)

    train_teams = load_teams(args.team_manifest, use_weights=args.use_manifest_weights)
    holdout_teams = load_teams(args.holdout_manifest) if args.eval_every > 0 else []
    holdout_pool = rl.TeamPool(holdout_teams, "championsvgc") if holdout_teams else None

    state_path = out / TRAINER_STATE_FILE
    resumed_state = None
    if args.resume:
        if not state_path.exists():
            raise FileNotFoundError(f"--resume requested but missing {state_path}")
        resumed_state = torch.load(state_path, map_location="cpu", weights_only=False)
        init_ckpt = str(args.init_from or resumed_state["ref_checkpoint"])
    else:
        if args.init_from is None:
            raise ValueError("--init-from is required unless --resume is set")
        init_ckpt = str(args.init_from)

    ref_policy = _align_dex_sizes(load_rust_policy(init_ckpt, device=device), device)
    for p in ref_policy.parameters():
        p.requires_grad_(False)
    ref_policy.eval()

    student = _align_dex_sizes(load_rust_policy(init_ckpt, device=device), device)
    if args.freeze_value_head:
        for p in student.value_head.parameters():
            p.requires_grad_(False)
    optimizer = build_optimizer(student, lr=args.learning_rate, weight_decay=args.weight_decay)

    start_wave = 1
    total_games = 0
    total_turn_decisions = 0
    total_preview_decisions = 0
    best_vs_ref = -1.0
    wave_files: list[str] = []
    wandb_run_id: str | None = None

    if resumed_state is not None:
        student.load_state_dict(resumed_state["model"])
        optimizer.load_state_dict(resumed_state["optimizer"])
        start_wave = int(resumed_state["wave_idx"]) + 1
        total_games = int(resumed_state["total_games"])
        total_turn_decisions = int(resumed_state["total_turn_decisions"])
        total_preview_decisions = int(resumed_state["total_preview_decisions"])
        best_vs_ref = float(resumed_state.get("best_vs_ref", -1.0))
        wave_files = [str(f) for f in (resumed_state.get("wave_files") or [])]
        if "rng_state" in resumed_state:
            rng.setstate(resumed_state["rng_state"])
        if "torch_rng_state" in resumed_state:
            torch.set_rng_state(resumed_state["torch_rng_state"])
        wandb_run_id = resumed_state.get("wandb_run_id")

    replay_turns: list[dict[str, np.ndarray]] = []
    replay_previews: list[dict[str, np.ndarray]] = []
    for fname in wave_files[-max(1, args.replay_waves) :]:
        wp = waves_dir / fname
        if wp.exists():
            td, pd = load_wave_npz(wp)
            replay_turns.append(td)
            replay_previews.append(pd)

    wandb_run = None
    if args.wandb_mode != "disabled":
        import wandb

        wandb_run = wandb.init(
            project=args.wandb_project or "pokemon-vgc-rust",
            entity=args.wandb_entity,
            name=args.wandb_run_name or out.name,
            id=wandb_run_id,
            resume="allow" if wandb_run_id else None,
            mode=args.wandb_mode,
            config={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        )
        wandb_run_id = wandb_run.id

    settings_path = out / "settings.json"
    settings_path.write_text(
        json.dumps(
            {
                **{k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
                "init_from": init_ckpt,
                "resolved_device": device,
                "pikapro_version": version("pikapro"),
                "parameter_count": sum(p.numel() for p in student.parameters()),
                "team_count": len(train_teams),
                "wandb_run_id": wandb_run_id,
            },
            indent=2,
        )
    )

    space = pikapro.ActionSpace("championsvgc")
    mask_width = 2 * space.slot_size + space.preview_size
    metrics_path = out / "metrics.jsonl"
    started = time.monotonic()

    try:
        for wave_idx in range(start_wave, args.waves + 1):
            w_t0 = time.monotonic()
            current_lr = scheduled_lr(
                wave_idx - 1,
                args.waves,
                max_lr=args.learning_rate,
                min_lr=args.min_learning_rate,
                schedule=args.lr_schedule,
            )
            for group in optimizer.param_groups:
                group["lr"] = current_lr

            turn_data, preview_data, collect_stats = collect_search_wave(
                student,
                ref_policy,
                train_teams,
                space,
                rng,
                games=args.games_per_wave,
                raw_opponent_fraction=args.raw_opponent_fraction,
                worlds=args.worlds,
                actions=args.actions,
                seeds=args.seeds,
                iterations=args.iterations,
                rollout_turns=args.rollout_turns,
                second_turn_branch=args.second_turn_branch,
                worst_case_weight=args.worst_case_weight,
                prior_bonus=args.prior_bonus,
                min_prior_prob=args.min_prior_prob,
                use_preview_search=not args.no_preview_search,
                preview_candidates=args.preview_candidates,
                preview_worlds=args.preview_worlds,
                preview_seeds=args.preview_seeds,
                preview_rollout_turns=args.preview_rollout_turns,
                preview_temp=args.preview_temp,
                min_target_prob=args.min_target_prob,
                top_k_actions=args.top_k_actions,
                min_preview_prob=args.min_preview_prob,
                top_k_preview=args.top_k_preview,
                progress_every=args.progress_every,
                seed_base=args.seed + wave_idx * 100003,
            )

            w_fname = f"wave_{wave_idx:04d}.npz"
            save_wave_npz(waves_dir / w_fname, turn_data, preview_data)
            wave_files.append(w_fname)
            replay_turns.append(turn_data)
            replay_previews.append(preview_data)
            if len(replay_turns) > max(1, args.replay_waves):
                replay_turns = replay_turns[-args.replay_waves :]
                replay_previews = replay_previews[-args.replay_waves :]

            total_games += int(collect_stats["collected_games"])
            total_turn_decisions += int(collect_stats["turn_records"])
            total_preview_decisions += int(collect_stats["preview_records"])

            train_turns = concat_wave_dicts(
                replay_turns, empty_turn_wave, space.slot_size, mask_width
            )
            train_previews = concat_wave_dicts(
                replay_previews, empty_preview_wave, space.preview_size
            )
            train_stats = train_search_distill_wave(
                student,
                ref_policy,
                optimizer,
                space,
                train_turns,
                train_previews,
                rng,
                epochs=args.epochs,
                batch_size=args.batch_size,
                value_weight=args.value_weight,
                value_search_blend=args.value_search_blend,
                preview_loss_weight=args.preview_loss_weight,
                ref_kl_coef=args.ref_kl_coef,
                target_kl=args.target_kl,
                max_grad_norm=args.max_grad_norm,
                disagreement_alpha=args.disagreement_alpha,
                max_sample_weight=args.max_sample_weight,
                value_ref_coef=args.value_ref_coef,
                freeze_value_head=args.freeze_value_head,
            )

            ckpt_path = out / f"policy_wave_{wave_idx:04d}.pt"
            save_rust_policy(ckpt_path, student)

            eval_stats: dict[str, float] = {}
            if holdout_pool is not None and (
                wave_idx % args.eval_every == 0 or wave_idx == args.waves
            ):
                if args.eval_games > 0:
                    eval_stats.update(
                        eval_rust_opponents(
                            student,
                            holdout_pool,
                            ["max_base_power", "simple_heuristics"],
                            games_per_opponent=args.eval_games,
                            threads=args.threads,
                            seed=args.seed + 900001,
                        )
                    )
                if args.eval_pairs > 0:
                    wr_ref = eval_student_vs_teacher(
                        student,
                        ref_policy,
                        holdout_pool,
                        pairs=args.eval_pairs,
                        threads=args.threads,
                        seed=args.seed + 920001,
                    )
                    eval_stats["eval_vs_ref"] = wr_ref
                    if wr_ref >= best_vs_ref:
                        best_vs_ref = wr_ref
                        save_rust_policy(out / "best_policy.pt", student)

            _save_state(
                out,
                student=student,
                optimizer=optimizer,
                wave_idx=wave_idx,
                total_games=total_games,
                total_turn_decisions=total_turn_decisions,
                total_preview_decisions=total_preview_decisions,
                best_vs_ref=best_vs_ref,
                rng=rng,
                wave_files=wave_files,
                ref_checkpoint=init_ckpt,
                wandb_run_id=wandb_run_id,
            )

            row = {
                "wave": wave_idx,
                "games": total_games,
                "total_turn_decisions": total_turn_decisions,
                "total_preview_decisions": total_preview_decisions,
                "buffer_turn_decisions": len(train_turns["obs"]),
                "buffer_preview_decisions": len(train_previews["obs"]),
                "lr": round(current_lr, 8),
                "wave_seconds": round(time.monotonic() - w_t0, 2),
                "elapsed_seconds": round(time.monotonic() - started, 2),
                **collect_stats,
                **train_stats,
                **eval_stats,
            }
            line = json.dumps(row, sort_keys=True)
            print(line, flush=True)
            with metrics_path.open("a") as f:
                f.write(line + "\n")
            if wandb_run is not None:
                wandb_run.log(row, step=wave_idx)
    finally:
        if wandb_run is not None:
            wandb_run.finish()

    final_path = out / "policy_final.pt"
    save_rust_policy(final_path, student)
    return final_path


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--team-manifest", type=Path, default=DEFAULT_MD_MANIFEST)
    parser.add_argument("--use-manifest-weights", action="store_true")
    parser.add_argument(
        "--holdout-manifest",
        type=Path,
        default=DEFAULT_MD_HOLDOUT if DEFAULT_MD_HOLDOUT.exists() else DEFAULT_HOLDOUT_MANIFEST,
    )
    parser.add_argument("--waves", type=int, default=16)
    parser.add_argument("--games-per-wave", type=int, default=160)
    parser.add_argument("--replay-waves", type=int, default=4)
    parser.add_argument("--raw-opponent-fraction", type=float, default=0.2)
    parser.add_argument("--worlds", type=int, default=6)
    parser.add_argument("--actions", type=int, default=6)
    parser.add_argument("--seeds", type=int, default=2)
    parser.add_argument("--iterations", type=int, default=800)
    parser.add_argument("--rollout-turns", type=int, default=1)
    parser.add_argument("--second-turn-branch", type=int, default=1)
    parser.add_argument("--worst-case-weight", type=float, default=0.5)
    parser.add_argument("--prior-bonus", type=float, default=0.025)
    parser.add_argument("--min-prior-prob", type=float, default=0.01)
    parser.add_argument("--no-preview-search", action="store_true")
    parser.add_argument("--preview-candidates", type=int, default=8)
    parser.add_argument("--preview-worlds", type=int, default=6)
    parser.add_argument("--preview-seeds", type=int, default=3)
    parser.add_argument("--preview-rollout-turns", type=int, default=3)
    parser.add_argument("--preview-temp", type=float, default=0.08)
    parser.add_argument("--min-target-prob", type=float, default=0.03)
    parser.add_argument("--top-k-actions", type=int, default=4)
    parser.add_argument("--min-preview-prob", type=float, default=0.03)
    parser.add_argument("--top-k-preview", type=int, default=6)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=256)
    parser.add_argument("--learning-rate", type=float, default=5e-6)
    parser.add_argument("--min-learning-rate", type=float, default=1e-6)
    parser.add_argument("--lr-schedule", default="cosine", choices=("cosine", "constant"))
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--value-weight", type=float, default=0.05)
    parser.add_argument("--value-search-blend", type=float, default=0.5)
    parser.add_argument("--value-ref-coef", type=float, default=0.25)
    parser.add_argument("--freeze-value-head", action="store_true")
    parser.add_argument("--disagreement-alpha", type=float, default=1.5)
    parser.add_argument("--max-sample-weight", type=float, default=4.0)
    parser.add_argument("--preview-loss-weight", type=float, default=1.0)
    parser.add_argument("--ref-kl-coef", type=float, default=0.08)
    parser.add_argument("--target-kl", type=float, default=0.03)
    parser.add_argument("--max-grad-norm", type=float, default=1.0)
    parser.add_argument("--eval-every", type=int, default=1)
    parser.add_argument("--eval-pairs", type=int, default=128)
    parser.add_argument("--eval-games", type=int, default=100)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--device", default="auto")
    parser.add_argument("--seed", type=int, default=37501)
    parser.add_argument("--progress-every", type=int, default=16)
    parser.add_argument(
        "--wandb-mode", default="disabled", choices=("disabled", "offline", "online")
    )
    parser.add_argument("--wandb-project", default=None)
    parser.add_argument("--wandb-entity", default=None)
    parser.add_argument("--wandb-run-name", default=None)
    args = parser.parse_args()
    run_distillation(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
