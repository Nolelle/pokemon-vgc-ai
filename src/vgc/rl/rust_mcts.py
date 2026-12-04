"""Batched Information-Set Simultaneous-Move MCTS (SM-MCTS) over Rust `pikapro` worlds.

Runs multi-turn Decoupled-PUCT lookahead across fog-safe reconstructed opponent worlds:
- At the root (`depth == 0`), our actions share world-weighted visit/value statistics
  across all sampled belief worlds (enforcing the public-information boundary so our move
  choice never peeks at hidden opponent sets), while each world keeps its own opponent tree.
- Inside each world (`depth >= 1`), both players branch via Decoupled PUCT over the top-K
  neural candidate joint orders, evaluating all wave leaves in one batched GPU/MPS pass.
"""

from __future__ import annotations

import dataclasses
from dataclasses import dataclass, field
from typing import Any, Sequence

import numpy as np
import pikapro

from vgc.models import PolicyConfig
from vgc.rl.replica_search import ReplicaSearchResult
from vgc.rl.rust_policy import RustFactoredPolicy
from vgc.rl.rust_search import (
    RustExactMirror,
    RustWorldRoot,
    _batch_resolve_forced_switches,
    _choice_str_from_slots,
    _extract_rust_request_meta,
    _factored_mask_for_battle,
    _reviving_fallback_result,
)


@dataclass(frozen=True)
class MctsConfig:
    """Hyperparameters for Batched Information-Set Simultaneous-Move MCTS."""

    worlds: int = 6
    root_actions: int = 6
    inner_actions: int = 4
    simulations: int = 96
    batch_size: int = 4
    c_puct: float = 1.25
    fpu_reduction: float = 0.15
    max_depth: int = 8
    max_root_chance: int = 2
    root_chance_threshold: int = 4
    virtual_loss: float = 0.35
    min_prior_prob: float = 0.01
    temperature: float = 1.0
    dirichlet_alpha: float = 0.0
    dirichlet_eps: float = 0.0


@dataclass(frozen=True)
class HybridConfig:
    """Hyperparameters for Hybrid Turn-1 Nash Matrix + Selective Deep SM-MCTS Refinement."""

    top_our: int = 3
    top_opp: int = 3
    simulations_per_cell: int = 24
    batch_size: int = 4
    inner_actions: int = 4
    c_puct: float = 1.25
    fpu_reduction: float = 0.15
    max_depth: int = 5
    virtual_loss: float = 0.35
    mcts_blend: float = 0.50
    top_prob_threshold: float = 0.78
    ev_gap_threshold: float = 0.15
    always_refine: bool = False


@dataclass
class _MctsNode:
    """Single-world state node in the Simultaneous-Move MCTS tree."""

    battle: pikapro.Battle
    depth: int
    terminal: bool
    terminal_value: float = 0.0
    expanded: bool = False
    node_n: int = 0
    node_w: float = 0.0
    init_value: float = 0.0
    our_actions: list[str] = field(default_factory=list)
    our_priors: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    our_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    our_w: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    our_pending: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    opp_actions: list[str] = field(default_factory=list)
    opp_priors: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    opp_n: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    opp_w: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    opp_pending: np.ndarray = field(default_factory=lambda: np.empty(0, dtype=np.float64))
    children: dict[tuple[int, int], list[_MctsNode]] = field(default_factory=dict)
    edge_n: dict[tuple[int, int], int] = field(default_factory=dict)


def _slot0_plan_key(choice_str: str) -> str:
    head = choice_str.split(",", 1)[0].strip()
    toks = head.split()
    if len(toks) >= 2 and toks[0] == "move":
        mega = " mega" if "mega" in toks[2:] else ""
        return f"move {toks[1]}{mega}"
    return head


def _filter_ranked_actions(
    pairs: list[tuple[int, int]],
    probs: np.ndarray,
    legal_list: list[str],
    space: pikapro.ActionSpace,
    obs_to_req: dict[int, int],
    *,
    limit: int,
    apply_diversity_pruning: bool,
    min_prior_prob: float,
) -> tuple[list[str], np.ndarray]:
    legal_set = set(legal_list)
    ranked: list[str] = []
    weights: list[float] = []
    seen_map: set[str] = set()
    seen_slot0: set[str] = set()

    for (a0, a1), prob in zip(pairs, probs, strict=True):
        if len(ranked) >= limit:
            break
        cstr = _choice_str_from_slots(a0, a1, space, obs_to_req)
        if cstr in legal_set and cstr not in seen_map:
            s0_key = _slot0_plan_key(cstr)
            if (
                apply_diversity_pruning
                and min_prior_prob > 0.0
                and len(ranked) >= 2
                and float(prob) < min_prior_prob
            ):
                if not (s0_key not in seen_slot0 and len(seen_slot0) < 3 and float(prob) >= 1e-4):
                    continue
            ranked.append(cstr)
            weights.append(max(float(prob), 1e-6))
            seen_map.add(cstr)
            seen_slot0.add(s0_key)

    if not ranked:
        ranked = legal_list[:limit]
        if not ranked:
            return ["<wait>"], np.ones(1, dtype=np.float64)
        return ranked, np.full(len(ranked), 1.0 / len(ranked), dtype=np.float64)

    arr = np.asarray(weights, dtype=np.float64)
    total = float(arr.sum())
    if total <= 0.0:
        arr = np.full(len(ranked), 1.0 / len(ranked), dtype=np.float64)
    else:
        arr /= total
    return ranked, arr


def _batch_eval_leaf_nodes(
    policy: RustFactoredPolicy,
    space: pikapro.ActionSpace,
    nodes: Sequence[_MctsNode],
    roots: Sequence[RustWorldRoot],
    *,
    our_limits: Sequence[int],
    opp_limits: Sequence[int],
    min_prior_prob: float,
) -> tuple[list[float], list[tuple[list[str], np.ndarray]], list[tuple[list[str], np.ndarray]]]:
    """Evaluate values & candidate action priors for all unexpanded leaves in one GPU/MPS batch."""
    import torch

    n_nodes = len(nodes)
    if n_nodes == 0:
        return [], [], []

    dev = policy.device
    s = policy.slot_size

    # Gather observations: first N entries are our-POV (needed for value + our actions if active),
    # followed by opponent-POV entries only where opponent is not waiting and has >1 legal choice.
    our_obs_list: list[np.ndarray] = []
    opp_obs_list: list[np.ndarray] = []
    opp_obs_map: dict[int, int] = {}
    our_legal_lists: list[list[str]] = []
    opp_legal_lists: list[list[str]] = []

    action_jobs: list[tuple[int, int, int, int, np.ndarray, int, dict[int, int], list[str], bool]] = []
    # Tuple fields: (node_idx, side_tag(0=our,1=opp), enc_row, limit, fmask, min_sw, obs_to_req, legal_list, apply_pruning)

    for ni, (node, root) in enumerate(zip(nodes, roots, strict=True)):
        b = node.battle
        our_idx = root.our_side_idx
        opp_idx = root.opp_side_idx

        our_obs = root.encode_obs(b, our_idx)
        our_obs_list.append(our_obs)
        our_rk = b.request_kind(our_idx)
        if our_rk == "wait":
            our_legal_lists.append(["<wait>"])
        else:
            legal = [str(c) for c in b.legal_choices(our_idx)]
            our_legal_lists.append(legal)
            if len(legal) > 1:
                fmask, min_sw, obs_to_req = _factored_mask_for_battle(b, our_idx, space, our_obs)
                action_jobs.append(
                    (
                        ni,
                        0,
                        ni,
                        int(our_limits[ni]),
                        fmask,
                        min_sw,
                        obs_to_req,
                        legal,
                        node.depth == 0,
                    )
                )

        opp_rk = b.request_kind(opp_idx)
        if opp_rk == "wait":
            opp_legal_lists.append(["<wait>"])
        else:
            legal_o = [str(c) for c in b.legal_choices(opp_idx)]
            opp_legal_lists.append(legal_o)
            if len(legal_o) > 1:
                opp_obs = root.encode_obs(b, opp_idx)
                opp_row = n_nodes + len(opp_obs_list)
                opp_obs_list.append(opp_obs)
                opp_obs_map[ni] = opp_row
                fmask_o, min_sw_o, obs_to_req_o = _factored_mask_for_battle(b, opp_idx, space, opp_obs)
                action_jobs.append(
                    (
                        ni,
                        1,
                        opp_row,
                        int(opp_limits[ni]),
                        fmask_o,
                        min_sw_o,
                        obs_to_req_o,
                        legal_o,
                        False,
                    )
                )

    all_obs_list = our_obs_list + opp_obs_list
    n_real = len(all_obs_list)
    obs_np = np.stack(all_obs_list, axis=0)
    if dev.type == "mps" and n_real > 0:
        pad_n = ((n_real + 63) // 64) * 64
        if pad_n != n_real:
            obs_pad = np.zeros((pad_n, obs_np.shape[1]), dtype=np.float32)
            obs_pad[:n_real] = obs_np
            x_in = torch.from_numpy(obs_pad).to(dev)
        else:
            x_in = torch.from_numpy(np.ascontiguousarray(obs_np, dtype=np.float32)).to(dev)
    else:
        x_in = torch.from_numpy(np.ascontiguousarray(obs_np, dtype=np.float32)).to(dev)

    with torch.no_grad():
        enc_all = policy.encode_board(x_in)
        if n_real != enc_all.context.shape[0]:
            enc_all = enc_all.index(torch.arange(n_real, device=dev))
        val_t, _ = policy.value_from_context(enc_all.context[:n_nodes])
        values_our = [float(v) for v in val_t.cpu().numpy().tolist()]

        our_out: list[tuple[list[str], np.ndarray]] = [
            (leg[:1] if leg else ["<wait>"], np.ones(1, dtype=np.float64))
            for leg in our_legal_lists
        ]
        opp_out: list[tuple[list[str], np.ndarray]] = [
            (leg[:1] if leg else ["<wait>"], np.ones(1, dtype=np.float64))
            for leg in opp_legal_lists
        ]

        if action_jobs:
            job_rows = np.asarray([j[2] for j in action_jobs], dtype=np.int64)
            job_masks = np.stack([j[4] for j in action_jobs], axis=0)
            job_ms = np.asarray([j[5] for j in action_jobs], dtype=np.uint8)
            job_row_t = torch.from_numpy(job_rows).to(dev)
            enc_jobs = enc_all.index(job_row_t)

            m0_t = torch.from_numpy(np.ascontiguousarray(job_masks[:, :s], dtype=bool)).to(dev)
            l0_t = policy.slot0_logits(enc_jobs).masked_fill(~m0_t, -1e9)
            lp0_np = torch.log_softmax(l0_t, dim=-1).cpu().numpy()

            flat_job: list[int] = []
            flat_a0: list[int] = []
            flat_lp0: list[float] = []
            for ji, job in enumerate(action_jobs):
                limit = job[3]
                is_our_root = job[8]
                fetch = max(limit, 16) if is_our_root else limit
                k0 = max(min(fetch, 8), 3)
                legal_a0 = np.flatnonzero(job_masks[ji, :s])
                if len(legal_a0) == 0:
                    continue
                top_a0 = legal_a0[np.argsort(-lp0_np[ji, legal_a0], kind="stable")][:k0]
                for a0_val in top_a0.tolist():
                    flat_job.append(ji)
                    flat_a0.append(int(a0_val))
                    flat_lp0.append(float(lp0_np[ji, a0_val]))

            if flat_job:
                fj_arr = np.asarray(flat_job, dtype=np.int64)
                a0_arr = np.asarray(flat_a0, dtype=np.int64)
                m1_arr = space.pair_mask(job_masks[fj_arr], job_ms[fj_arr], a0_arr)

                fj_t = torch.from_numpy(fj_arr).to(dev)
                a0_t = torch.from_numpy(a0_arr).to(dev)
                m1_t = torch.from_numpy(np.ascontiguousarray(m1_arr, dtype=bool)).to(dev)
                l1_t = policy.slot1_logits(enc_jobs.index(fj_t), a0_t).masked_fill(~m1_t, -1e9)
                lp1_np = torch.log_softmax(l1_t, dim=-1).cpu().numpy()

                per_job: list[list[tuple[float, int, int]]] = [[] for _ in action_jobs]
                for flat_i, (ji, a0_val, lp0_val) in enumerate(
                    zip(flat_job, flat_a0, flat_lp0, strict=True)
                ):
                    limit = action_jobs[ji][3]
                    is_our_root = action_jobs[ji][8]
                    per_a1 = max(limit, 4) if is_our_root else limit
                    legal_a1 = np.flatnonzero(m1_arr[flat_i])
                    if len(legal_a1) == 0:
                        continue
                    top_a1 = legal_a1[np.argsort(-lp1_np[flat_i, legal_a1], kind="stable")][:per_a1]
                    for a1_val in top_a1.tolist():
                        per_job[ji].append((lp0_val + float(lp1_np[flat_i, a1_val]), a0_val, int(a1_val)))

                for ji, job in enumerate(action_jobs):
                    ni, side_tag, _row, limit, _fm, _ms, obs_to_req, legal_list, is_our_root = job
                    scored = per_job[ji]
                    if not scored:
                        continue
                    scored.sort(key=lambda t: -t[0])
                    cap = max(limit, 16) if is_our_root else max(limit * 2, 6)
                    top = scored[:cap]
                    lps = np.asarray([t[0] for t in top], dtype=np.float64)
                    lps -= float(np.max(lps))
                    probs = np.exp(lps)
                    probs /= float(np.sum(probs))
                    cands, priors = _filter_ranked_actions(
                        [(t[1], t[2]) for t in top],
                        probs,
                        legal_list,
                        space,
                        obs_to_req,
                        limit=limit,
                        apply_diversity_pruning=is_our_root,
                        min_prior_prob=min_prior_prob,
                    )
                    if side_tag == 0:
                        our_out[ni] = (cands, priors)
                    else:
                        opp_out[ni] = (cands, priors)

    return values_our, our_out, opp_out


def _puct_select(
    n_arr: np.ndarray,
    w_arr: np.ndarray,
    pending_arr: np.ndarray,
    priors: np.ndarray,
    parent_n: float,
    parent_q: float,
    *,
    c_puct: float,
    fpu_reduction: float,
    virtual_loss: float,
    negate_value: bool = False,
) -> int:
    if len(priors) <= 1:
        return 0
    n_eff = n_arr + pending_arr
    tot_n = max(1.0, parent_n + float(pending_arr.sum()))
    sqrt_n = float(np.sqrt(tot_n))
    signed_w = -w_arr if negate_value else w_arr
    signed_parent_q = -parent_q if negate_value else parent_q
    fpu = signed_parent_q - fpu_reduction

    q_vals = np.where(
        n_eff > 0.0,
        (signed_w - virtual_loss * pending_arr) / np.maximum(n_eff, 1e-9),
        fpu,
    )
    u_vals = c_puct * priors * (sqrt_n / (1.0 + n_eff))
    return int(np.argmax(q_vals + u_vals))


def search_rust_battle_mcts(
    world_roots: Sequence[RustWorldRoot],
    world_weights: Sequence[float],
    policy: RustFactoredPolicy,
    space: pikapro.ActionSpace,
    *,
    config: MctsConfig | None = None,
    seed: int = 1,
) -> tuple[ReplicaSearchResult[str], dict[str, Any]]:
    """Run Batched Information-Set Simultaneous-Move MCTS across `world_roots`."""
    if not world_roots:
        raise ValueError("need at least one world root")
    cfg = config or MctsConfig()
    rng = np.random.default_rng(seed)

    weights = np.asarray(world_weights, dtype=np.float64)
    w_sum = float(weights.sum())
    weights = weights / w_sum if w_sum > 0.0 else np.full(len(world_roots), 1.0 / len(world_roots))

    # Initialize & batch-evaluate all W root nodes in a single pass.
    world_nodes: list[_MctsNode] = []
    eval_nodes: list[_MctsNode] = []
    eval_roots: list[RustWorldRoot] = []
    eval_our_lims: list[int] = []
    eval_opp_lims: list[int] = []

    for root in world_roots:
        b = root.battle
        if b.over:
            tv = 0.0 if b.winner is None else (1.0 if b.winner == root.our_side_idx else -1.0)
            node = _MctsNode(battle=b, depth=0, terminal=True, terminal_value=tv, expanded=True)
        else:
            node = _MctsNode(battle=b, depth=0, terminal=False)
            eval_nodes.append(node)
            eval_roots.append(root)
            eval_our_lims.append(cfg.root_actions)
            eval_opp_lims.append(cfg.root_actions)
        world_nodes.append(node)

    if eval_nodes:
        vals, our_res, opp_res = _batch_eval_leaf_nodes(
            policy,
            space,
            eval_nodes,
            eval_roots,
            our_limits=eval_our_lims,
            opp_limits=eval_opp_lims,
            min_prior_prob=cfg.min_prior_prob,
        )
        for node, val, our_pair, opp_pair in zip(
            eval_nodes, vals, our_res, opp_res, strict=True
        ):
            _init_expanded_node(node, val, our_pair, opp_pair)

    # Shared Information-Set root actions & priors across all worlds.
    non_term_roots = [n for n in world_nodes if not n.terminal]
    if not non_term_roots:
        avg_v = float(sum(float(weights[wi]) * n.terminal_value for wi, n in enumerate(world_nodes)))
        legal0 = [str(c) for c in world_roots[0].battle.legal_choices(world_roots[0].our_side_idx)]
        act0 = legal0[0] if legal0 else "<wait>"
        return (
            ReplicaSearchResult(
                actions=(act0,),
                probabilities=(1.0,),
                value=avg_v,
                opponent_probabilities=tuple((1.0,) for _ in world_nodes),
                opponent_actions=tuple(("<wait>",) for _ in world_nodes),
                exploitability=0.0,
            ),
            {"simulations_run": 0, "nodes_expanded": 0, "max_depth_reached": 0, "mean_depth": 0.0},
        )

    our_actions_root = non_term_roots[0].our_actions
    our_priors_root = non_term_roots[0].our_priors.copy()
    if cfg.dirichlet_eps > 0.0 and cfg.dirichlet_alpha > 0.0 and len(our_actions_root) > 1:
        noise = rng.dirichlet(np.full(len(our_actions_root), cfg.dirichlet_alpha))
        our_priors_root = (1.0 - cfg.dirichlet_eps) * our_priors_root + cfg.dirichlet_eps * noise
        our_priors_root /= float(our_priors_root.sum())

    if len(our_actions_root) <= 1:
        init_v = float(sum(float(weights[wi]) * n.init_value for wi, n in enumerate(world_nodes)))
        return (
            ReplicaSearchResult(
                actions=(our_actions_root[0],),
                probabilities=(1.0,),
                value=init_v,
                opponent_probabilities=tuple(
                    tuple(n.opp_priors.tolist()) if n.opp_actions else (1.0,) for n in world_nodes
                ),
                opponent_actions=tuple(
                    tuple(n.opp_actions) if n.opp_actions else ("<wait>",) for n in world_nodes
                ),
                exploitability=0.0,
            ),
            {
                "simulations_run": 0,
                "nodes_expanded": len(eval_nodes),
                "max_depth_reached": 0,
                "mean_depth": 0.0,
            },
        )

    n_our_root = len(our_actions_root)
    shared_our_n = np.zeros(n_our_root, dtype=np.float64)
    shared_our_w = np.zeros(n_our_root, dtype=np.float64)
    shared_our_pending = np.zeros(n_our_root, dtype=np.float64)
    shared_root_n = 0.0
    shared_root_w = 0.0
    root_init_v = float(sum(float(weights[wi]) * n.init_value for wi, n in enumerate(world_nodes)))

    # Pre-build per-world legal maps so submitted shared actions are always valid in every world.
    world_legal_sets = [
        set(str(c) for c in r.battle.legal_choices(r.our_side_idx))
        if r.battle.request_kind(r.our_side_idx) != "wait"
        else {"<wait>"}
        for r in world_roots
    ]

    total_sims_per_world = max(1, int(cfg.simulations))
    wave_b = max(1, int(cfg.batch_size))
    n_waves = (total_sims_per_world + wave_b - 1) // wave_b

    sims_run = 0
    nodes_expanded = len(eval_nodes)
    max_depth_reached = 0
    depth_sum = 0

    for _wave in range(n_waves):
        k_wave = min(wave_b, total_sims_per_world - (sims_run // len(world_roots)))
        if k_wave <= 0:
            break

        # Trajectory records for this wave:
        # (wi, path_steps=[(node, i, j, is_root)], leaf_node, spawned_clone_flag)
        trajs: list[tuple[int, list[tuple[_MctsNode, int, int, bool]], _MctsNode]] = []
        new_clones: list[pikapro.Battle] = []
        new_turns: list[int] = []
        new_roots: list[RustWorldRoot] = []
        new_nodes: list[_MctsNode] = []

        leaves_to_eval_map: dict[int, tuple[_MctsNode, RustWorldRoot]] = {}

        for wi, (root, root_node) in enumerate(zip(world_roots, world_nodes, strict=True)):
            ww = float(weights[wi])
            for _bi in range(k_wave):
                if root_node.terminal:
                    trajs.append((wi, [], root_node))
                    continue

                cur = root_node
                path: list[tuple[_MctsNode, int, int, bool]] = []
                while True:
                    if cur.depth == 0:
                        parent_q = shared_root_w / shared_root_n if shared_root_n > 0.0 else root_init_v
                        i = _puct_select(
                            shared_our_n,
                            shared_our_w,
                            shared_our_pending,
                            our_priors_root,
                            shared_root_n,
                            parent_q,
                            c_puct=cfg.c_puct,
                            fpu_reduction=cfg.fpu_reduction,
                            virtual_loss=cfg.virtual_loss,
                            negate_value=False,
                        )
                        opp_parent_q = cur.node_w / cur.node_n if cur.node_n > 0 else cur.init_value
                        j = _puct_select(
                            cur.opp_n,
                            cur.opp_w,
                            cur.opp_pending,
                            cur.opp_priors,
                            float(cur.node_n),
                            opp_parent_q,
                            c_puct=cfg.c_puct,
                            fpu_reduction=cfg.fpu_reduction,
                            virtual_loss=cfg.virtual_loss,
                            negate_value=True,
                        )
                        shared_our_pending[i] += ww
                        cur.opp_pending[j] += 1.0
                        path.append((cur, i, j, True))
                    else:
                        pq = cur.node_w / cur.node_n if cur.node_n > 0 else cur.init_value
                        i = _puct_select(
                            cur.our_n,
                            cur.our_w,
                            cur.our_pending,
                            cur.our_priors,
                            float(cur.node_n),
                            pq,
                            c_puct=cfg.c_puct,
                            fpu_reduction=cfg.fpu_reduction,
                            virtual_loss=cfg.virtual_loss,
                            negate_value=False,
                        )
                        j = _puct_select(
                            cur.opp_n,
                            cur.opp_w,
                            cur.opp_pending,
                            cur.opp_priors,
                            float(cur.node_n),
                            pq,
                            c_puct=cfg.c_puct,
                            fpu_reduction=cfg.fpu_reduction,
                            virtual_loss=cfg.virtual_loss,
                            negate_value=True,
                        )
                        cur.our_pending[i] += 1.0
                        cur.opp_pending[j] += 1.0
                        path.append((cur, i, j, False))

                    edge_key = (i, j)
                    ch_list = cur.children.setdefault(edge_key, [])
                    ev = cur.edge_n.get(edge_key, 0)
                    cur.edge_n[edge_key] = ev + 1
                    max_c = cfg.max_root_chance if cur.depth == 0 else 1
                    should_spawn = (len(ch_list) == 0) or (
                        max_c > 1
                        and len(ch_list) < max_c
                        and ev >= cfg.root_chance_threshold * len(ch_list)
                    )

                    if should_spawn:
                        our_c = our_actions_root[i] if cur.depth == 0 else cur.our_actions[i]
                        if cur.depth == 0 and our_c not in world_legal_sets[wi]:
                            our_c = next(iter(world_legal_sets[wi]))
                        opp_c = cur.opp_actions[j]
                        fseed = tuple(map(int, rng.integers(0, 2**16, size=4)))
                        clone = cur.battle.fork(seed=fseed)
                        st_turn = int(clone.turn)
                        if our_c != "<wait>" and clone.request_kind(root.our_side_idx) != "wait":
                            clone.submit(root.our_side_idx, our_c)
                        if not clone.over and opp_c != "<wait>" and clone.request_kind(root.opp_side_idx) != "wait":
                            clone.submit(root.opp_side_idx, opp_c)
                        child = _MctsNode(battle=clone, depth=cur.depth + 1, terminal=False)
                        ch_list.append(child)
                        new_clones.append(clone)
                        new_turns.append(st_turn)
                        new_roots.append(root)
                        new_nodes.append(child)
                        trajs.append((wi, path, child))
                        break

                    child = ch_list[ev % len(ch_list)]
                    if child.terminal:
                        trajs.append((wi, path, child))
                        break
                    if not child.expanded:
                        leaves_to_eval_map[id(child)] = (child, root)
                        trajs.append((wi, path, child))
                        break
                    cur = child

        nodes_expanded += _expand_wave_leaves(
            policy,
            space,
            new_clones,
            new_turns,
            new_roots,
            new_nodes,
            leaves_to_eval_map,
            max_depth=cfg.max_depth,
            inner_actions=cfg.inner_actions,
        )

        # Backpropagate exact values & clear virtual loss across every trajectory in this wave.
        for wi, path, leaf in trajs:
            ww = float(weights[wi])
            v_leaf = leaf.terminal_value if leaf.terminal else leaf.init_value
            if leaf.depth > max_depth_reached:
                max_depth_reached = leaf.depth
            depth_sum += leaf.depth
            sims_run += 1

            for node, i, j, is_root in reversed(path):
                node.node_n += 1
                node.node_w += v_leaf
                node.opp_pending[j] = max(0.0, node.opp_pending[j] - 1.0)
                node.opp_n[j] += 1.0
                node.opp_w[j] += v_leaf
                if is_root:
                    shared_our_pending[i] = max(0.0, shared_our_pending[i] - ww)
                    shared_our_n[i] += ww
                    shared_our_w[i] += ww * v_leaf
                    shared_root_n += ww
                    shared_root_w += ww * v_leaf
                else:
                    node.our_pending[i] = max(0.0, node.our_pending[i] - 1.0)
                    node.our_n[i] += 1.0
                    node.our_w[i] += v_leaf

    # Compute final root policy from normalized visit counts.
    if float(shared_our_n.sum()) <= 0.0:
        probs = our_priors_root
    elif cfg.temperature <= 1e-3:
        probs = np.zeros_like(shared_our_n)
        probs[int(np.argmax(shared_our_n))] = 1.0
    elif abs(cfg.temperature - 1.0) < 1e-6:
        probs = shared_our_n / float(shared_our_n.sum())
    else:
        scaled = np.power(np.maximum(shared_our_n, 0.0), 1.0 / cfg.temperature)
        s_tot = float(scaled.sum())
        probs = scaled / s_tot if s_tot > 0.0 else our_priors_root

    opp_probs_all = []
    opp_acts_all = []
    for n in world_nodes:
        if n.opp_actions:
            tot_o = float(n.opp_n.sum())
            op_p = n.opp_n / tot_o if tot_o > 0.0 else n.opp_priors
            opp_probs_all.append(tuple(float(x) for x in op_p.tolist()))
            opp_acts_all.append(tuple(n.opp_actions))
        else:
            opp_probs_all.append((1.0,))
            opp_acts_all.append(("<wait>",))

    root_q = float(np.clip(shared_root_w / max(1.0, shared_root_n), -1.0, 1.0)) if shared_root_n > 0.0 else root_init_v
    result = ReplicaSearchResult(
        actions=tuple(our_actions_root),
        probabilities=tuple(float(x) for x in probs.tolist()),
        value=root_q,
        opponent_probabilities=tuple(opp_probs_all),
        opponent_actions=tuple(opp_acts_all),
        exploitability=0.0,
    )
    stats = {
        "simulations_run": sims_run,
        "nodes_expanded": nodes_expanded,
        "max_depth_reached": max_depth_reached,
        "mean_depth": round(depth_sum / max(1, sims_run), 2),
        "root_visits": [round(float(x), 1) for x in shared_our_n.tolist()],
        "root_q": round(root_q, 4),
    }
    return result, stats


def _init_expanded_node(
    node: _MctsNode,
    val: float,
    our_pair: tuple[list[str], np.ndarray],
    opp_pair: tuple[list[str], np.ndarray],
) -> None:
    """Populate a newly evaluated `_MctsNode` with value and action priors."""
    node.init_value = val
    if node.terminal:
        node.terminal_value = val
    else:
        o_acts, o_pr = our_pair
        e_acts, e_pr = opp_pair
        node.our_actions = o_acts
        node.our_priors = o_pr
        node.our_n = np.zeros(len(o_acts), dtype=np.float64)
        node.our_w = np.zeros(len(o_acts), dtype=np.float64)
        node.our_pending = np.zeros(len(o_acts), dtype=np.float64)
        node.opp_actions = e_acts
        node.opp_priors = e_pr
        node.opp_n = np.zeros(len(e_acts), dtype=np.float64)
        node.opp_w = np.zeros(len(e_acts), dtype=np.float64)
        node.opp_pending = np.zeros(len(e_acts), dtype=np.float64)
    node.expanded = True


def _expand_wave_leaves(
    policy: RustFactoredPolicy,
    space: pikapro.ActionSpace,
    new_clones: list[pikapro.Battle],
    new_turns: list[int],
    new_roots: list[RustWorldRoot],
    new_nodes: list[_MctsNode],
    leaves_to_eval_map: dict[int, tuple[_MctsNode, RustWorldRoot]],
    *,
    max_depth: int,
    inner_actions: int,
) -> int:
    """Resolve forced switches on new children and batch-evaluate wave leaves."""
    if new_clones:
        _batch_resolve_forced_switches(new_clones, new_turns, new_roots, policy, space)
        for child, root in zip(new_nodes, new_roots, strict=True):
            if child.battle.over:
                child.terminal = True
                child.terminal_value = (
                    0.0
                    if child.battle.winner is None
                    else (1.0 if child.battle.winner == root.our_side_idx else -1.0)
                )
                child.expanded = True
            else:
                if child.depth >= max_depth:
                    child.terminal = True
                leaves_to_eval_map[id(child)] = (child, root)

    if not leaves_to_eval_map:
        return 0

    batch_nodes = [v[0] for v in leaves_to_eval_map.values()]
    batch_roots = [v[1] for v in leaves_to_eval_map.values()]
    batch_lims = [inner_actions] * len(batch_nodes)
    vals, our_res, opp_res = _batch_eval_leaf_nodes(
        policy,
        space,
        batch_nodes,
        batch_roots,
        our_limits=batch_lims,
        opp_limits=batch_lims,
        min_prior_prob=0.0,
    )
    for node, val, our_pair, opp_pair in zip(
        batch_nodes, vals, our_res, opp_res, strict=True
    ):
        _init_expanded_node(node, val, our_pair, opp_pair)
    return len(batch_nodes)


def _batch_refine_post_turn1_mcts(
    clones: Sequence[pikapro.Battle],
    roots: Sequence[RustWorldRoot],
    policy: RustFactoredPolicy,
    space: pikapro.ActionSpace,
    config: HybridConfig,
    *,
    seed: int = 1,
) -> tuple[list[float], dict[str, Any]]:
    """Refine a batch of post-Turn-1 clones using cross-subtree batched Decoupled PUCT."""
    if not clones:
        return (
            [],
            {
                "subtrees": 0,
                "simulations_run": 0,
                "nodes_expanded": 0,
                "max_depth_reached": 0,
                "mean_depth": 0.0,
            },
        )

    rng = np.random.default_rng(seed)
    sub_nodes: list[_MctsNode] = []
    eval_nodes: list[_MctsNode] = []
    eval_roots: list[RustWorldRoot] = []

    for clone, root in zip(clones, roots, strict=True):
        if clone.over:
            tv = 0.0 if clone.winner is None else (1.0 if clone.winner == root.our_side_idx else -1.0)
            sub_nodes.append(
                _MctsNode(
                    battle=clone,
                    depth=0,
                    terminal=True,
                    terminal_value=tv,
                    expanded=True,
                    init_value=tv,
                )
            )
        else:
            node = _MctsNode(battle=clone, depth=0, terminal=False)
            sub_nodes.append(node)
            eval_nodes.append(node)
            eval_roots.append(root)

    if eval_nodes:
        eval_lims = [config.inner_actions] * len(eval_nodes)
        vals, our_res, opp_res = _batch_eval_leaf_nodes(
            policy,
            space,
            eval_nodes,
            eval_roots,
            our_limits=eval_lims,
            opp_limits=eval_lims,
            min_prior_prob=0.0,
        )
        for node, val, our_pair, opp_pair in zip(
            eval_nodes, vals, our_res, opp_res, strict=True
        ):
            _init_expanded_node(node, val, our_pair, opp_pair)

    sims_per_cell = max(0, int(config.simulations_per_cell))
    wave_b = max(1, int(config.batch_size))
    n_waves = (sims_per_cell + wave_b - 1) // wave_b

    sims_run = 0
    nodes_expanded = len(eval_nodes)
    max_depth_reached = 0
    depth_sum = 0

    for _wave in range(n_waves):
        done_per_cell = sims_run // len(sub_nodes)
        k_wave = min(wave_b, sims_per_cell - done_per_cell)
        if k_wave <= 0:
            break

        trajs: list[tuple[list[tuple[_MctsNode, int, int]], _MctsNode]] = []
        new_clones: list[pikapro.Battle] = []
        new_turns: list[int] = []
        new_roots: list[RustWorldRoot] = []
        new_nodes: list[_MctsNode] = []
        leaves_to_eval_map: dict[int, tuple[_MctsNode, RustWorldRoot]] = {}

        for sub_root, world_root in zip(sub_nodes, roots, strict=True):
            for _bi in range(k_wave):
                if sub_root.terminal:
                    trajs.append(([], sub_root))
                    continue

                cur = sub_root
                path: list[tuple[_MctsNode, int, int]] = []
                while True:
                    if not cur.our_actions or not cur.opp_actions:
                        trajs.append((path, cur))
                        break
                    pq = cur.node_w / cur.node_n if cur.node_n > 0 else cur.init_value
                    i = _puct_select(
                        cur.our_n,
                        cur.our_w,
                        cur.our_pending,
                        cur.our_priors,
                        float(cur.node_n),
                        pq,
                        c_puct=config.c_puct,
                        fpu_reduction=config.fpu_reduction,
                        virtual_loss=config.virtual_loss,
                        negate_value=False,
                    )
                    j = _puct_select(
                        cur.opp_n,
                        cur.opp_w,
                        cur.opp_pending,
                        cur.opp_priors,
                        float(cur.node_n),
                        pq,
                        c_puct=config.c_puct,
                        fpu_reduction=config.fpu_reduction,
                        virtual_loss=config.virtual_loss,
                        negate_value=True,
                    )
                    cur.our_pending[i] += 1.0
                    cur.opp_pending[j] += 1.0
                    path.append((cur, i, j))

                    edge_key = (i, j)
                    ch_list = cur.children.setdefault(edge_key, [])
                    ev = cur.edge_n.get(edge_key, 0)
                    cur.edge_n[edge_key] = ev + 1
                    if not ch_list:
                        our_c = cur.our_actions[i]
                        opp_c = cur.opp_actions[j]
                        fseed = tuple(map(int, rng.integers(0, 2**16, size=4)))
                        clone = cur.battle.fork(seed=fseed)
                        st_turn = int(clone.turn)
                        if our_c != "<wait>" and clone.request_kind(world_root.our_side_idx) != "wait":
                            clone.submit(world_root.our_side_idx, our_c)
                        if not clone.over and opp_c != "<wait>" and clone.request_kind(world_root.opp_side_idx) != "wait":
                            clone.submit(world_root.opp_side_idx, opp_c)
                        child = _MctsNode(battle=clone, depth=cur.depth + 1, terminal=False)
                        ch_list.append(child)
                        new_clones.append(clone)
                        new_turns.append(st_turn)
                        new_roots.append(world_root)
                        new_nodes.append(child)
                        trajs.append((path, child))
                        break

                    child = ch_list[0]
                    if child.terminal:
                        trajs.append((path, child))
                        break
                    if not child.expanded:
                        leaves_to_eval_map[id(child)] = (child, world_root)
                        trajs.append((path, child))
                        break
                    cur = child

        nodes_expanded += _expand_wave_leaves(
            policy,
            space,
            new_clones,
            new_turns,
            new_roots,
            new_nodes,
            leaves_to_eval_map,
            max_depth=config.max_depth,
            inner_actions=config.inner_actions,
        )

        for path, leaf in trajs:
            v_leaf = leaf.terminal_value if leaf.terminal else leaf.init_value
            if leaf.depth > max_depth_reached:
                max_depth_reached = leaf.depth
            depth_sum += leaf.depth
            sims_run += 1

            for node, i, j in reversed(path):
                node.node_n += 1
                node.node_w += v_leaf
                node.our_pending[i] = max(0.0, node.our_pending[i] - 1.0)
                node.our_n[i] += 1.0
                node.our_w[i] += v_leaf
                node.opp_pending[j] = max(0.0, node.opp_pending[j] - 1.0)
                node.opp_n[j] += 1.0
                node.opp_w[j] += v_leaf

    refined_values: list[float] = []
    for node in sub_nodes:
        if node.terminal:
            refined_values.append(float(node.terminal_value))
        elif node.node_n > 0:
            refined_values.append(float(np.clip(node.node_w / float(node.node_n), -1.0, 1.0)))
        else:
            refined_values.append(float(node.init_value))

    stats = {
        "subtrees": len(sub_nodes),
        "simulations_run": sims_run,
        "nodes_expanded": nodes_expanded,
        "max_depth_reached": max_depth_reached,
        "mean_depth": round(depth_sum / max(1, sims_run), 2),
    }
    return refined_values, stats


def search_public_mcts(
    battle: Any,
    packed_team: str,
    policy: RustFactoredPolicy,
    *,
    worlds: int = 6,
    actions: int = 6,
    simulations: int = 96,
    batch_size: int = 4,
    c_puct: float = 1.25,
    max_depth: int = 8,
    seed: int = 1,
    mirror: RustExactMirror | None = None,
    memory: Any = None,
    config: MctsConfig | None = None,
) -> tuple[ReplicaSearchResult[str], dict[str, Any]]:
    """Run fog-safe SM-MCTS from a live/public `Battle` matching `search_public_rust` contract."""
    if not 1 <= worlds <= 16 or not 1 <= actions <= 8:
        raise ValueError("worlds/actions must be within 1..16 / 1..8")
    reviving_res = _reviving_fallback_result(battle, search_mode="mcts")
    if reviving_res is not None:
        return reviving_res
    eff_cfg = config or MctsConfig(
        worlds=worlds,
        root_actions=actions,
        simulations=simulations,
        batch_size=batch_size,
        c_puct=c_puct,
        max_depth=max_depth,
    )
    p_cfg = dataclasses.replace(PolicyConfig(), exact_search_total_hypotheses=eff_cfg.worlds)
    space = pikapro.ActionSpace("championsvgc")

    private = {
        key: vars(battle).pop(key)
        for key in ("_vgc_direct_root", "_vgc_direct_side")
        if key in vars(battle)
    }
    if mirror is None:
        mirror = RustExactMirror(packed_team, p_cfg)

    try:
        hypotheses = mirror.hypotheses(battle, memory=memory, worlds=eff_cfg.worlds)
        world_roots = [mirror.build(battle, hyp, memory=memory) for hyp in hypotheses]
        world_weights = [hyp.weight for hyp in hypotheses]
        result, mcts_stats = search_rust_battle_mcts(
            world_roots,
            world_weights,
            policy,
            space,
            config=eff_cfg,
            seed=seed,
        )
        root_slot_moves, root_team_species = _extract_rust_request_meta(
            world_roots[0].battle.request(world_roots[0].our_side_idx)
        )
        audit = dict(mirror.last_hypothesis_audit)
        audit["root_slot_moves"] = root_slot_moves
        audit["root_team_species"] = root_team_species
        audit["search_mode"] = "mcts"
        audit["mcts"] = mcts_stats
        return result, audit
    finally:
        vars(battle).update(private)


def search_public_hybrid(
    battle: Any,
    packed_team: str,
    policy: RustFactoredPolicy,
    *,
    worlds: int = 6,
    actions: int = 6,
    seeds: int = 4,
    iterations: int = 2000,
    seed: int = 1,
    mirror: RustExactMirror | None = None,
    memory: Any = None,
    hybrid_config: HybridConfig | None = None,
    worst_case_weight: float = 0.5,
    min_prior_prob: float = 0.01,
    prior_bonus: float = 0.025,
) -> tuple[ReplicaSearchResult[str], dict[str, Any]]:
    """Run Turn-1 Nash Matrix search with selective deep SM-MCTS refinement on contested lines."""
    from vgc.rl.rust_search import search_public_rust

    return search_public_rust(
        battle,
        packed_team,
        policy,
        worlds=worlds,
        actions=actions,
        seeds=seeds,
        iterations=iterations,
        seed=seed,
        mirror=mirror,
        memory=memory,
        worst_case_weight=worst_case_weight,
        min_prior_prob=min_prior_prob,
        prior_bonus=prior_bonus,
        rollout_turns=1,
        second_turn_top_k=3,
        second_turn_branch=1,
        hybrid_mcts=hybrid_config or HybridConfig(),
    )
