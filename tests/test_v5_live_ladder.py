"""Critical-behavior tests for live Showdown V5 loading, public boundaries, and search."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path
import sys

import numpy as np
import pikapro
import pytest
import torch

from vgc.actions import enumerate_joint_orders
from vgc.config import FORMAT_ID
from vgc.decision_trace import current_trace, start_trace
from vgc.models import PolicyConfig
from vgc.rl.context_order import CONTEXT_OBS_SIZE, ContextOrder
from vgc.rl.env import DirectBattle, choice_string
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_policy import (
    RICH_MON_WIDTH,
    RICH_OBS_SIZE,
    RustFactoredPolicy,
    save_rust_policy,
)
from vgc.rl.rust_search import (
    _factored_mask_for_battle,
    search_public_rust,
    search_teampreview_rust,
)
from vgc.rl.v5_campaign import CampaignPolicy
from vgc.rl.v5_live import (
    V5LivePolicy,
    V5RustExactMirror,
    _scale_history_moves,
    clone_context_order,
    load_live_rust_policy,
)

REPO_ROOT = Path(__file__).resolve().parents[1]
TEAM_PATH = REPO_ROOT / "teams" / "md_ladder_01.packed.txt"
REAL_V5C_CKPT = REPO_ROOT / "runs" / "v5_extended" / "12600000" / "C" / "policy_1500000.pt"

if str(REPO_ROOT / "ladder") not in sys.path:
    sys.path.insert(0, str(REPO_ROOT / "ladder"))
import run_ladder  # noqa: E402


def _make_synthetic_v5_checkpoint(
    path: Path,
    *,
    arm: str = "C",
    layers: int = 2,
    width: int = 64,
    scales: dict[str, float | None] | None = None,
    depth_format: bool = False,
) -> tuple[CampaignPolicy, Path]:
    torch.manual_seed(17)
    base = RustFactoredPolicy(width=width, layers=layers, policy_version=4)
    campaign_arm = "v4" if arm in ("A", "v4") else "v5"
    model = CampaignPolicy(base, campaign_arm).eval().requires_grad_(False)
    with torch.no_grad():
        model.history_proj.weight.normal_(std=0.1)
        model.token_order.weight.normal_(std=0.1)
        model.partner_gate.weight.normal_(std=0.1)
        model.move_delta[-1].weight.normal_(std=0.05)

    eff_scales = scales if scales is not None else {"A": None, "B": 1.0, "C": 0.1, "D": 0.0}
    scale = eff_scales.get(arm)
    if campaign_arm == "v5" and scale is not None and float(scale) != 1.0:
        model.history_proj.move_scale = float(scale)
        model.history_proj.register_forward_pre_hook(_scale_history_moves)

    if depth_format:
        payload = {
            "depth": layers,
            "plan": {"parent": {"scales": eff_scales}},
            "history": [{"games": 20000}],
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
    else:
        payload = {
            "arm": arm,
            "games": 100000,
            "config": {"scales": eff_scales},
            "model": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        }
    torch.save(payload, path)
    return model, path


def _sample_context_obs(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    raw = np.zeros(RICH_OBS_SIZE, dtype=np.float32)
    mons = raw[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    mons[:, 0] = np.arange(1, 13)
    mons[:, 8] = 1.0
    mons[[0, 1, 6, 7], 3] = [1.0, 2.0, 1.0, 2.0]
    mons[[0, 1], 4:8] = [[1, 2, 3, 4], [5, 6, 7, 8]]
    mons[:, 15] = 0.8
    co = ContextOrder()
    co.observe(
        [
            "|switch|p1a: Froslass|Froslass, L50, F|100/100",
            "|switch|p1b: Salamence|Salamence, L50, M|100/100",
            "|switch|p2a: Regidrago|Regidrago, L50|100/100",
            "|switch|p2b: Whimsicott|Whimsicott, L50, F|100/100",
            "|turn|1",
            "|-sidestart|p2: foe|move: Tailwind",
            "|move|p2b: Whimsicott|Moonblast|p1a: Froslass",
            "|-damage|p1a: Froslass|62/100",
            "|move|p1a: Froslass|Blizzard|p2a: Regidrago|[spread] p2a,p2b",
            "|-damage|p2a: Regidrago|40/100",
            "|-damage|p2b: Whimsicott|10/100",
            "|turn|2",
        ]
    )
    obs = co.encode(raw, 0)
    obs += rng.normal(0.0, 0.0, size=obs.shape).astype(np.float32)
    return obs


@torch.no_grad()
def test_load_live_rust_policy_real_v5c_bit_exact() -> None:
    if not REAL_V5C_CKPT.is_file():
        pytest.skip(f"Real V5 C checkpoint not present at {REAL_V5C_CKPT}")

    from selfplay import train_v5_extended as base

    # Compare against the frozen training plan, including its original catalog pin.
    # The installed Showdown may have moved since this checkpoint was produced.
    assert base.digest(REAL_V5C_CKPT) == (
        "4b6f888b998048ab7985c942c93398278c408a2d82702c1bfa8c99656f3ccbd9"
    )
    from selfplay.v5_depth_resume import setup

    _, plan, _ = setup(12600000)
    cfg = plan["parent"]
    ref = base.snapshot(base.ROOT / "12600000", "C", 1500000, cfg, "cpu")
    live = load_live_rust_policy(REAL_V5C_CKPT, device="cpu")
    assert isinstance(live, V5LivePolicy)
    assert live.arm_label == "C"
    assert live.move_scale == pytest.approx(0.1)
    assert live.games == 1500000
    assert live.expects_context_obs is True

    obs_ctx = torch.from_numpy(np.stack([_sample_context_obs(0), _sample_context_obs(1)]))
    obs_rich = obs_ctx[:, :RICH_OBS_SIZE]
    a0 = torch.tensor([0, 40], dtype=torch.long)

    ref_enc = ref.encode_board(obs_ctx)
    live_enc = live.encode_board(obs_ctx)
    torch.testing.assert_close(live.slot0_logits(live_enc), ref.slot0_logits(ref_enc), rtol=0, atol=0)
    torch.testing.assert_close(
        live.slot1_logits(live_enc, a0), ref.slot1_logits(ref_enc, a0), rtol=0, atol=0
    )
    torch.testing.assert_close(
        live.value_from_context(live_enc.context)[0],
        ref.value_from_context(ref_enc.context)[0],
        rtol=0,
        atol=0,
    )
    torch.testing.assert_close(
        live.preview_logits(live.encode_board(obs_rich)),
        ref.preview_logits(ref.encode_board(obs_rich)),
        rtol=0,
        atol=0,
    )


@torch.no_grad()
@pytest.mark.parametrize(
    ("arm", "depth_format", "layers", "expected_ctx", "expected_scale", "expected_label"),
    [
        ("A", False, 2, False, None, "A"),
        ("B", False, 2, True, 1.0, "B"),
        ("C", False, 2, True, 0.1, "C"),
        ("D", False, 2, True, 0.0, "D"),
        ("C", True, 4, True, 0.1, "C-d4"),
    ],
)
def test_load_live_rust_policy_variants_and_scale_hook(
    tmp_path: Path,
    arm: str,
    depth_format: bool,
    layers: int,
    expected_ctx: bool,
    expected_scale: float | None,
    expected_label: str,
) -> None:
    ckpt_path = tmp_path / f"v5_{arm}_{layers}.pt"
    ref, _ = _make_synthetic_v5_checkpoint(
        ckpt_path, arm=arm, layers=layers, depth_format=depth_format
    )
    loaded = load_live_rust_policy(ckpt_path, device="cpu")
    assert isinstance(loaded, V5LivePolicy)
    assert loaded.arm_label == expected_label
    assert loaded.layers == layers
    assert loaded.expects_context_obs is expected_ctx
    assert loaded.move_scale == expected_scale

    obs = torch.from_numpy(np.stack([_sample_context_obs(0), _sample_context_obs(1)]))
    a0 = torch.tensor([1, 40], dtype=torch.long)
    torch.testing.assert_close(
        loaded.slot1_logits(loaded.encode_board(obs), a0),
        ref.slot1_logits(ref.encode_board(obs), a0),
        rtol=0,
        atol=0,
    )

    if arm == "C" and not depth_format:
        b_path = tmp_path / "v5_C_as_B.pt"
        raw_ckpt = torch.load(ckpt_path, map_location="cpu", weights_only=True)
        raw_ckpt["config"]["scales"]["C"] = 1.0
        torch.save(raw_ckpt, b_path)
        unscaled = load_live_rust_policy(b_path, device="cpu")
        assert not torch.allclose(
            loaded.slot0_logits(loaded.encode_board(obs)),
            unscaled.slot0_logits(unscaled.encode_board(obs)),
        )


def test_missing_history_scale_is_refused_not_guessed(tmp_path: Path) -> None:
    """A model played at the wrong scale still looks sane but loses many more games."""
    path = tmp_path / "v5_C.pt"
    _make_synthetic_v5_checkpoint(path, arm="C")
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    del ckpt["config"]
    torch.save(ckpt, path)
    with pytest.raises(ValueError, match="history move scale"):
        load_live_rust_policy(path, device="cpu")

    torch.save(dict(**ckpt, move_scale=0.1), path)
    assert load_live_rust_policy(path, device="cpu").move_scale == 0.1


def test_load_live_rust_policy_v4_passthrough_and_fail_closed(tmp_path: Path) -> None:
    v4_path = save_rust_policy(
        tmp_path / "v4.pt", RustFactoredPolicy(width=32, layers=1, policy_version=4).eval()
    )
    v4_loaded = load_live_rust_policy(v4_path, device="cpu")
    assert isinstance(v4_loaded, RustFactoredPolicy)

    bad_path = tmp_path / "bad.pt"
    torch.save({"rust_policy_version": 99, "model": {}}, bad_path)
    with pytest.raises(ValueError, match="unsupported rust policy checkpoint version"):
        load_live_rust_policy(bad_path, device="cpu")


def test_v5_public_private_boundary_and_obs_shape_guard(tmp_path: Path) -> None:
    ckpt_path = tmp_path / "v5_c.pt"
    _make_synthetic_v5_checkpoint(ckpt_path, arm="C")
    live = load_live_rust_policy(ckpt_path, device="cpu")
    assert isinstance(live, V5LivePolicy)

    space = pikapro.ActionSpace("championsvgc")
    mask = np.ones(2 * space.slot_size + space.preview_size, dtype=bool)
    with pytest.raises(ValueError, match="1449-float ContextOrder"):
        live.top_joint_actions(np.zeros(RICH_OBS_SIZE, dtype=np.float32), mask, 0, space)

    raw = np.zeros(RICH_OBS_SIZE, dtype=np.float32)
    mons = raw[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    mons[:, 0] = np.arange(1, 13)
    mons[:, 8] = 1.0
    mons[[0, 1, 6, 7], 3] = [1.0, 2.0, 1.0, 2.0]

    common_prefix = [
        "|switch|p1a: Froslass|Froslass, L50, F|100/100",
        "|switch|p1b: Salamence|Salamence, L50, M|100/100",
        "|switch|p2a: Regidrago|Regidrago, L50|100/100",
        "|switch|p2b: Whimsicott|Whimsicott, L50, F|100/100",
        "|turn|1",
        "|move|p2b: Whimsicott|Moonblast|p1a: Froslass",
    ]
    h1 = ContextOrder()
    h1.observe(
        [
            *common_prefix,
            "|split|p2",
            "|-damage|p2b: Whimsicott|182/200",
            "|-damage|p2b: Whimsicott|91/100",
            '|request|{"side":{"pokemon":[{"item":"choicescarf"}]}}',
        ]
    )
    h2 = ContextOrder()
    h2.observe(
        [
            *common_prefix,
            "|split|p2",
            "|-damage|p2b: Whimsicott|111/123",
            "|-damage|p2b: Whimsicott|91/100",
            '|request|{"side":{"pokemon":[{"item":"focus_sash"}]}}',
        ]
    )
    obs1 = h1.encode(raw, 0)
    obs2 = h2.encode(raw, 0)
    np.testing.assert_array_equal(obs1, obs2)
    torch.testing.assert_close(
        live.slot0_logits(live.encode_board(torch.from_numpy(obs1).unsqueeze(0))),
        live.slot0_logits(live.encode_board(torch.from_numpy(obs2).unsqueeze(0))),
        rtol=0,
        atol=0,
    )


def test_clone_context_order_isolates_branches() -> None:
    co = ContextOrder()
    co.observe(
        [
            "|switch|p1a: Froslass|Froslass, L50, F|100/100",
            "|switch|p1b: Salamence|Salamence, L50, M|100/100",
            "|switch|p2a: Regidrago|Regidrago, L50|100/100",
            "|switch|p2b: Whimsicott|Whimsicott, L50, F|100/100",
            "|-weather|RainDance|[from] ability: Drizzle",
            "|turn|1",
            "|-sidestart|p1: p1|move: Tailwind",
            "|move|p1a: Froslass|Blizzard|p2a: Regidrago",
            "|move|p2a: Regidrago|Dragon Energy|p1a: Froslass",
            "|-weather|RainDance|[upkeep]",
            "|turn|2",
        ]
    )
    raw = np.zeros(RICH_OBS_SIZE, dtype=np.float32)
    mons = raw[: 12 * RICH_MON_WIDTH].reshape(12, RICH_MON_WIDTH)
    mons[:, 0] = np.arange(1, 13)
    mons[:, 8] = 1.0
    mons[[0, 1, 6, 7], 3] = [1.0, 2.0, 1.0, 2.0]
    before = co.encode(raw, 0)

    cloned = clone_context_order(co)
    np.testing.assert_array_equal(cloned.encode(raw, 0), before)

    cloned.observe(
        [
            "|-fieldstart|move: Trick Room",
            "|move|p2a: Regidrago|Draco Meteor|p1a: Froslass",
            "|-miss|p2a: Regidrago|p1a: Froslass",
            "|-weather|none",
            "|turn|3",
        ]
    )
    np.testing.assert_array_equal(co.encode(raw, 0), before)
    assert not np.array_equal(cloned.encode(raw, 0), before)


@pytest.mark.parametrize("seat", ["p1", "p2"])
def test_v5_mirror_search_and_ladder_player_end_to_end(tmp_path: Path, seat: str) -> None:
    ckpt_path = tmp_path / f"v5_c_{seat}.pt"
    _make_synthetic_v5_checkpoint(ckpt_path, arm="C")
    live = load_live_rust_policy(ckpt_path, device="cpu")
    team = TEAM_PATH.read_text().strip()

    for mode in ("rust", "rust-search"):
        player = run_ladder._make_session_player(
            checkpoint_path=ckpt_path,
            device="cpu",
            policy_mode=mode,
            replica_worlds=2,
            replica_actions=3,
            replica_seeds=1,
            replica_iterations=200,
            artifacts_dir=tmp_path / f"artifacts_{mode}_{seat}",
            log_path=tmp_path / f"log_{mode}_{seat}.jsonl",
            session_id=f"unit-{mode}-{seat}",
            config=PolicyConfig(),
            team=team,
            battle_format=FORMAT_ID,
            start_listening=False,
        )
        assert player.uses_v5_history is True
        tag = f"v5-e2e-{mode}-{seat}"
        with ReplicaRustWorker() as worker:
            usernames = (
                {"p1": player.username, "p2": "foe"}
                if seat == "p1"
                else {"p1": "foe", "p2": player.username}
            )
            live_battle = DirectBattle.start(
                worker, tag, team, team, seed=[3, 5, 7, 9], usernames=usernames
            )

            def _feed(lines: list[str]) -> None:
                for line in lines:
                    parts = line.split("|")
                    if len(parts) > 1:
                        player._observe_raw_protocol_line(tag, parts)

            try:
                _feed(live_battle.last_lines[seat])
                pv_battle = live_battle.battles[seat]
                pv_battle._battle_tag = tag
                pv_cmd = player.decide_teampreview(pv_battle)
                assert pv_cmd.startswith("/team ") and len(pv_cmd.split()[1]) == 4

                # Advance past preview and Turn 1 so public history becomes non-zero on Turn 2.
                res = live_battle.step(
                    {
                        "p1": pv_cmd.replace("/", "") if seat == "p1" else "team 1234",
                        "p2": pv_cmd.replace("/", "") if seat == "p2" else "team 1234",
                    }
                )
                _feed(res.lines[seat])

                b1 = live_battle.battles[seat]
                b1._battle_tag = tag
                legal1 = enumerate_joint_orders(b1)
                start_trace()
                order1 = player.decide(b1)
                assert order1 in legal1

                other = "p2" if seat == "p1" else "p1"
                res2 = live_battle.step(
                    {
                        seat: choice_string(order1),
                        other: choice_string(enumerate_joint_orders(live_battle.battles[other])[0]),
                    }
                )
                _feed(res2.lines[seat])
                b2 = live_battle.battles[seat]
                b2._battle_tag = tag
                if not b2.finished:
                    legal2 = enumerate_joint_orders(b2)
                    start_trace()
                    order2 = player.decide(b2)
                    assert order2 in legal2
                    trace2 = current_trace()
                    assert trace2 is not None
                    note = trace2.notes.get("rust_decision")
                    assert isinstance(note, dict)
                    assert note["arch"] == "v5"
                    assert note["v5_arm"] == "C"
                    assert note["history_nonzero"] is True
                assert player.fallback_count == 0
                assert getattr(player, "rust_search_unmatched", 0) == 0

                if mode == "rust-search" and not b2.finished:
                    mirror = player._get_rust_mirror()
                    assert isinstance(mirror, V5RustExactMirror)
                    hyps = mirror.hypotheses(b2, memory=player._memory_for(b2), worlds=2)
                    root = mirror.build(b2, hyps[0], memory=player._memory_for(b2))
                    # Verify fog-of-war masking and 1449-float observation width.
                    root_obs = root.encode_obs(root.battle, root.our_side_idx)
                    assert root_obs.shape == (CONTEXT_OBS_SIZE,)
                    assert np.any(root_obs[RICH_OBS_SIZE:V5_OBS_SIZE] != 0)
                    space = pikapro.ActionSpace("championsvgc")
                    fmask, min_sw, _ = _factored_mask_for_battle(
                        root.battle, root.our_side_idx, space, root_obs
                    )
                    pairs, probs, _ = live.top_joint_actions(
                        root_obs, fmask, min_sw, space, limit=2
                    )
                    assert len(pairs) >= 1 and np.isfinite(probs).all()
                    res_s, audit_s = search_public_rust(
                        b2,
                        team,
                        live,
                        worlds=2,
                        actions=3,
                        seeds=1,
                        iterations=200,
                        mirror=mirror,
                        memory=player._memory_for(b2),
                    )
                    assert len(res_s.actions) >= 1
                    assert sum(res_s.probabilities) == pytest.approx(1.0, abs=1e-5)
                    assert not audit_s.get("cancelled")

                    sess = player._session_for(tag)
                    pv_res, pv_audit = search_teampreview_rust(
                        pv_battle,
                        team,
                        live,
                        sess.obs,
                        np.ones(space.preview_size, dtype=bool),
                        worlds=2,
                        candidates=4,
                        seeds=1,
                        rollout_turns=1,
                        seed=7,
                    )
                    assert pv_res.startswith("/team ") and "chosen" in pv_audit
            finally:
                live_battle.close()
                mirror_cfg = replace(PolicyConfig(), exact_search_total_hypotheses=2)
                assert mirror_cfg.exact_search_total_hypotheses == 2
