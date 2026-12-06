"""Critical-behavior tests for Phase D search-to-policy distillation."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import pytest

TEAM_01 = Path(__file__).resolve().parents[1] / "teams" / "md_ladder_01.packed.txt"
TEAM_02 = Path(__file__).resolve().parents[1] / "teams" / "md_ladder_02.packed.txt"


@pytest.fixture(autouse=True)
def _require_rust_stack():
    global pikapro, torch, BattleMemory, PolicyConfig, DirectBattle, ReplicaRustWorker
    global RustFactoredPolicy, load_rust_policy, save_rust_policy
    global RustExactMirror, _extract_rust_request_meta, _factored_mask_for_battle
    global search_public_rust, search_teampreview_rust
    global build_optimizer, build_preview_search_target, build_turn_search_target
    global collect_search_wave, load_wave_npz, save_wave_npz, train_search_distill_wave

    pikapro = pytest.importorskip("pikapro")
    torch = pytest.importorskip("torch")

    from selfplay.distill_search_rust import (
        build_preview_search_target as _build_preview_search_target,
        build_turn_search_target as _build_turn_search_target,
        collect_search_wave as _collect_search_wave,
        load_wave_npz as _load_wave_npz,
        save_wave_npz as _save_wave_npz,
        train_search_distill_wave as _train_search_distill_wave,
    )
    from selfplay.train_rust_vec import build_optimizer as _build_optimizer
    from vgc.battle_memory import BattleMemory as _BattleMemory
    from vgc.models import PolicyConfig as _PolicyConfig
    from vgc.rl.env import DirectBattle as _DirectBattle
    from vgc.rl.replica_engine import ReplicaRustWorker as _ReplicaRustWorker
    from vgc.rl.rust_policy import (
        RustFactoredPolicy as _RustFactoredPolicy,
        load_rust_policy as _load_rust_policy,
        save_rust_policy as _save_rust_policy,
    )
    from vgc.rl.rust_search import (
        RustExactMirror as _RustExactMirror,
        _extract_rust_request_meta as _extract_req_meta,
        _factored_mask_for_battle as _fmask_for_battle,
        search_public_rust as _search_public_rust,
        search_teampreview_rust as _search_teampreview_rust,
    )

    BattleMemory = _BattleMemory
    PolicyConfig = _PolicyConfig
    DirectBattle = _DirectBattle
    ReplicaRustWorker = _ReplicaRustWorker
    RustFactoredPolicy = _RustFactoredPolicy
    load_rust_policy = _load_rust_policy
    save_rust_policy = _save_rust_policy
    RustExactMirror = _RustExactMirror
    _extract_rust_request_meta = _extract_req_meta
    _factored_mask_for_battle = _fmask_for_battle
    search_public_rust = _search_public_rust
    search_teampreview_rust = _search_teampreview_rust
    build_optimizer = _build_optimizer
    build_preview_search_target = _build_preview_search_target
    build_turn_search_target = _build_turn_search_target
    collect_search_wave = _collect_search_wave
    load_wave_npz = _load_wave_npz
    save_wave_npz = _save_wave_npz
    train_search_distill_wave = _train_search_distill_wave


def _strip_items(packed: str) -> str:
    out = []
    for slot in packed.split("]"):
        fields = slot.split("|")
        fields[2] = ""
        out.append("|".join(fields))
    return "]".join(out)


def test_phase_d_search_targets_fog_of_war_invariant():
    """Mutating hidden opponent items must not change student obs or teacher search targets."""
    t1 = TEAM_01.read_text().strip()
    t2_real = TEAM_02.read_text().strip()
    t2_stripped = _strip_items(t2_real)

    torch.manual_seed(7)
    policy = RustFactoredPolicy(width=32, layers=1, policy_version=4).eval()
    space = pikapro.ActionSpace("championsvgc")

    results = []
    for idx, t2 in enumerate((t2_real, t2_stripped)):
        with ReplicaRustWorker() as worker:
            gid = f"fog-{idx}"
            db = DirectBattle.start(worker, gid, t1, t2, seed=[11, 22, 33, 44])
            mem = BattleMemory(gid)
            mem.our_role = "p1"
            for s_name in ("p1",):
                lines = db.last_lines.get(s_name) or []
                mem.observe_protocol([line.split("|") for line in lines if line])
                setattr(db.battles[s_name], "_vgc_battle_memory", mem)
            # Non-triggering lead pair (Salamence slot 2 + Heatran slot 3 vs Gholdengo slot 3 + Basculegion slot 5)
            db.step({"p1": "team 2314", "p2": "team 3512"})
            lines = db.last_lines.get("p1") or []
            mem.observe_protocol([line.split("|") for line in lines if line])
            setattr(db.battles["p1"], "_vgc_battle_memory", mem)

            rust_b = worker._games[gid].battle
            obs = rust_b.encode_rich(0)
            fmask, min_sw, _ = _factored_mask_for_battle(rust_b, 0, space, obs)
            mirror = RustExactMirror(t1, PolicyConfig(exact_search_total_hypotheses=2))
            res, _ = search_public_rust(
                db.battles["p1"],
                t1,
                policy,
                worlds=2,
                actions=4,
                seeds=1,
                iterations=80,
                seed=99,
                mirror=mirror,
                memory=mem,
                rollout_turns=1,
                second_turn_branch=1,
            )
            tgt = build_turn_search_target(
                rust_b,
                0,
                obs,
                fmask,
                min_sw,
                space,
                res.actions,
                res.probabilities,
                res.value,
            )
            assert tgt is not None
            results.append(tgt)
            db.close()

    a, b = results
    np.testing.assert_array_equal(a["obs"], b["obs"])
    np.testing.assert_array_equal(a["mask"], b["mask"])
    np.testing.assert_array_equal(a["pi0"], b["pi0"])
    np.testing.assert_array_equal(a["cond_a0"], b["cond_a0"])
    np.testing.assert_array_equal(a["cond_w"], b["cond_w"])
    np.testing.assert_array_equal(a["cond_pi1"], b["cond_pi1"])
    assert float(a["v_search"]) == pytest.approx(float(b["v_search"]), abs=0.0)


def test_turn_and_preview_target_decomposition_exact():
    """Verify factored `(pi0, cond_pi1)` and 90-group `pi_pv` reconstruct teacher probabilities."""
    t1 = TEAM_01.read_text().strip()
    t2 = TEAM_02.read_text().strip()
    torch.manual_seed(11)
    policy = RustFactoredPolicy(width=32, layers=1, policy_version=4).eval()
    space = pikapro.ActionSpace("championsvgc")

    with ReplicaRustWorker() as worker:
        gid = "decomp"
        db = DirectBattle.start(worker, gid, t1, t2, seed=[5, 6, 7, 8])
        mem = BattleMemory(gid)
        mem.our_role = "p1"
        mem.observe_protocol([line.split("|") for line in (db.last_lines.get("p1") or []) if line])
        setattr(db.battles["p1"], "_vgc_battle_memory", mem)

        rust_b = worker._games[gid].battle
        pv_obs = rust_b.encode_rich(0)
        pv_mask = np.ones(space.preview_size, dtype=bool)
        cmd, pv_audit = search_teampreview_rust(
            db.battles["p1"],
            t1,
            policy,
            pv_obs,
            pv_mask,
            candidates=4,
            worlds=2,
            seeds=1,
            rollout_turns=1,
            min_prior_prob=0.001,
            seed=123,
        )
        all_cands = pv_audit.get("all_candidates") or []
        assert len(all_cands) >= 2
        pv_group_ids = policy.preview_group_ids.cpu().numpy()
        pv_tgt = build_preview_search_target(
            pv_obs, pv_mask, all_cands, pv_group_ids, temperature=0.08
        )
        assert pv_tgt is not None
        assert float(pv_tgt["pi_pv"].sum()) == pytest.approx(1.0, abs=1e-5)
        assert np.all(pv_tgt["pi_pv"][~pv_mask] == 0.0)
        # Every member inside a canonical (lead2, back2) group must share exact equal mass.
        g0 = int(pv_tgt["top_group"])
        g_members = np.flatnonzero(pv_mask & (pv_group_ids == g0))
        assert np.allclose(pv_tgt["pi_pv"][g_members], pv_tgt["pi_pv"][g_members[0]])

        db.step({"p1": cmd.lstrip("/"), "p2": "team 1234"})
        mem.observe_protocol([line.split("|") for line in (db.last_lines.get("p1") or []) if line])
        setattr(db.battles["p1"], "_vgc_battle_memory", mem)

        obs = rust_b.encode_rich(0)
        fmask, min_sw, _ = _factored_mask_for_battle(rust_b, 0, space, obs)
        mirror = RustExactMirror(t1, PolicyConfig(exact_search_total_hypotheses=2))
        res, _ = search_public_rust(
            db.battles["p1"],
            t1,
            policy,
            worlds=2,
            actions=5,
            seeds=1,
            iterations=100,
            seed=456,
            mirror=mirror,
            memory=mem,
            rollout_turns=1,
            second_turn_branch=1,
        )
        tgt = build_turn_search_target(
            rust_b, 0, obs, fmask, min_sw, space, res.actions, res.probabilities, res.value
        )
        assert tgt is not None
        assert float(tgt["pi0"].sum()) == pytest.approx(1.0, abs=1e-5)
        assert float(tgt["cond_w"].sum()) == pytest.approx(1.0, abs=1e-5)

        reconstructed_total = 0.0
        for k in range(len(tgt["cond_a0"])):
            a0 = int(tgt["cond_a0"][k])
            w = float(tgt["cond_w"][k])
            if a0 < 0:
                assert w == 0.0
                continue
            assert w == pytest.approx(float(tgt["pi0"][a0]), abs=1e-6)
            assert float(tgt["cond_pi1"][k].sum()) == pytest.approx(1.0, abs=1e-5)
            reconstructed_total += float((w * tgt["cond_pi1"][k]).sum())
        assert reconstructed_total == pytest.approx(1.0, abs=1e-5)
        db.close()


def test_phase_d_collect_train_and_npz_smoke(tmp_path):
    """End-to-end 2-game CPU smoke pass: collect, NPZ round-trip, distill update, checkpoint save."""
    t1 = TEAM_01.read_text().strip()
    t2 = TEAM_02.read_text().strip()
    torch.manual_seed(17)
    student = RustFactoredPolicy(width=32, layers=1, policy_version=4).eval()
    ref_policy = RustFactoredPolicy(width=32, layers=1, policy_version=4).eval()
    ref_policy.load_state_dict(student.state_dict())
    before = {k: v.detach().clone() for k, v in student.state_dict().items()}

    space = pikapro.ActionSpace("championsvgc")
    rng = random.Random(17)
    turn_data, preview_data, stats = collect_search_wave(
        student,
        ref_policy,
        [t1, t2],
        space,
        rng,
        games=2,
        raw_opponent_fraction=0.0,
        worlds=2,
        actions=3,
        seeds=1,
        iterations=40,
        rollout_turns=1,
        second_turn_branch=1,
        worst_case_weight=0.5,
        prior_bonus=0.025,
        min_prior_prob=0.01,
        use_preview_search=True,
        preview_candidates=3,
        preview_worlds=2,
        preview_seeds=1,
        preview_rollout_turns=1,
        preview_temp=0.08,
        seed_base=42,
    )
    assert stats["collected_games"] == 2.0
    assert len(turn_data["obs"]) > 0
    assert len(preview_data["obs"]) == 4

    npz_path = save_wave_npz(tmp_path / "wave_0001.npz", turn_data, preview_data)
    t_loaded, p_loaded = load_wave_npz(npz_path)
    np.testing.assert_array_equal(turn_data["obs"], t_loaded["obs"])
    np.testing.assert_array_equal(preview_data["pi_pv"], p_loaded["pi_pv"])

    opt = build_optimizer(student, lr=5e-4, weight_decay=0.01)
    metrics = train_search_distill_wave(
        student,
        ref_policy,
        opt,
        space,
        t_loaded,
        p_loaded,
        rng,
        epochs=2,
        batch_size=8,
        value_weight=0.5,
        value_search_blend=0.5,
        preview_loss_weight=1.0,
        ref_kl_coef=0.08,
        target_kl=0.5,
        max_grad_norm=1.0,
    )
    assert metrics["updates"] >= 2.0
    assert np.isfinite(metrics["loss"])
    assert np.isfinite(metrics["turn_kl"])
    assert np.isfinite(metrics["preview_kl"])

    changed = any(
        not torch.equal(before[k], v.detach()) for k, v in student.state_dict().items()
    )
    assert changed

    ckpt = save_rust_policy(tmp_path / "student.pt", student)
    reloaded = load_rust_policy(ckpt, device="cpu", auto_expand_dex=False)
    assert reloaded.policy_version == 4


def test_turn_target_semantic_remapping_swapped_moves_and_mismatch_guard():
    """Verify swapped mirror move slots remap semantically and impossible moves drop cleanly."""
    t1 = TEAM_01.read_text().strip()
    t2 = TEAM_02.read_text().strip()
    space = pikapro.ActionSpace("championsvgc")

    with ReplicaRustWorker() as worker:
        db = DirectBattle.start(worker, "remap", t1, t2, seed=[1, 2, 3, 4])
        db.step({"p1": "team 1234", "p2": "team 1234"})
        rust_b = worker._games["remap"].battle
        obs = rust_b.encode_rich(0)
        fmask, min_sw, _ = _factored_mask_for_battle(rust_b, 0, space, obs)
        true_moves, true_species = _extract_rust_request_meta(rust_b.request(0))

        # Find a real legal choice whose Slot 0 uses move 2 (1-based).
        real_move2_choice = next(
            c for c in rust_b.legal_choices(0) if str(c).split(",")[0].strip().startswith("move 2")
        )
        # Swap move 1 and move 2 in root_slot_moves so root's "move 1 ..." means real move 2.
        swapped_moves = [list(mvs) for mvs in true_moves]
        swapped_moves[0][0], swapped_moves[0][1] = swapped_moves[0][1], swapped_moves[0][0]
        parts = [p.strip() for p in str(real_move2_choice).split(",")]
        swapped_slot0 = "move 1" + parts[0][len("move 2") :]
        swapped_choice_str = f"{swapped_slot0}, {parts[1]}"

        tgt = build_turn_search_target(
            rust_b,
            0,
            obs,
            fmask,
            min_sw,
            space,
            [swapped_choice_str],
            [1.0],
            0.25,
            root_slot_moves=swapped_moves,
            root_team_species=true_species,
        )
        assert tgt is not None
        assert float(tgt["pi0"].sum()) == pytest.approx(1.0, abs=1e-6)
        expected_a0 = int(space.encode_slot(real_move2_choice.actions[0]))
        expected_a1 = int(space.encode_slot(real_move2_choice.actions[1]))
        assert int(tgt["top_a0"]) == expected_a0
        assert int(tgt["top_a1"]) == expected_a1

        # Impossible root moves (e.g. Ditto Transform mismatch) must drop cleanly instead of mis-mapping.
        bogus_moves = [["splash", "splash", "splash", "splash"], list(true_moves[1])]
        dropped = build_turn_search_target(
            rust_b,
            0,
            obs,
            fmask,
            min_sw,
            space,
            [swapped_choice_str],
            [1.0],
            0.25,
            root_slot_moves=bogus_moves,
            root_team_species=true_species,
            min_mapped_mass=0.5,
        )
        assert dropped is None
        db.close()
