"""Pure-Python / PyTorch unit tests for the Rust search & trainer logic.

These tests intentionally avoid importing or instantiating `pikapro` so they
always run in CI's `unit` job even when the optional patched Rust engine is
not installed.
"""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from vgc.battle_memory import BattleMemory
from vgc.rl.rust_search import (
    _dedup_preview_groups,
    _our_public_knowledge,
    _solve_2x2_zero_sum,
)


def test_turn2_nash_solver_and_preview_dedup() -> None:
    """Verify exact 2x2 zero-sum Nash values and symmetric preview deduplication."""
    # Pure saddle point: row 0 guarantees +0.4 against both opp responses.
    assert abs(_solve_2x2_zero_sum([[0.4, 0.8], [-0.2, 0.9]]) - 0.4) < 1e-9
    # Symmetric matching pennies (Protect vs Attack mindgame): exact mixed Nash value is 0.0.
    assert abs(_solve_2x2_zero_sum([[0.5, -0.5], [-0.5, 0.5]]) - 0.0) < 1e-9
    # Asymmetric mixed game: [[3, 0], [1, 2]] -> v = (6 - 0) / (3 - 0 - 1 + 2) = 1.5.
    assert abs(_solve_2x2_zero_sum([[3.0, 0.0], [1.0, 2.0]]) - 1.5) < 1e-9
    # 3x3 zero-sum Rock-Paper-Scissors value must be ~0.0 (not truncated to 2x2!).
    rps = [[0.0, -1.0, 1.0], [1.0, 0.0, -1.0], [-1.0, 1.0, 0.0]]
    assert abs(_solve_2x2_zero_sum(rps)) < 0.05

    # Back-order duplicates (0,1,2,3) and (0,1,3,2) + lead swap (1,0,2,3) merge and sum probs.
    orders = np.array([[0, 1, 2, 3], [0, 1, 3, 2], [1, 0, 2, 3], [0, 2, 1, 3]], dtype=np.int64)
    grouped = _dedup_preview_groups([0, 1, 2, 3], [0.30, 0.25, 0.15, 0.20], orders)
    assert len(grouped) == 2
    assert grouped[0][0] == 0 and abs(grouped[0][2] - 0.70) < 1e-9
    assert grouped[1][0] == 3 and abs(grouped[1][2] - 0.20) < 1e-9


def test_our_public_knowledge_reveals_only_public_protocol_facts() -> None:
    """Simulated opponent sees our publicly revealed items/abilities/moves, never hidden ones."""
    packed = (
        "Tyranitar||AssaultVest|SandStream|RockSlide,Crunch,LowKick,Protect|Adamant|32,32,,,,2||||50|]"
        "Sneasler||FocusSash|Unburden|FakeOut,CloseCombat,DireClaw,Protect|Jolly|,32,,,,32||||50|]"
        "Gholdengo||LifeOrb|GoodAsGold|MakeItRain,ShadowBall,NastyPlot,Protect|Modest|,,2,32,,32||||50|]"
        "Incineroar||SafetyGoggles|Intimidate|FakeOut,FlareBlitz,KnockOff,PartingShot|Careful|32,,16,,18,||||50|"
    )
    mem = BattleMemory("test", our_role="p1")
    mem.observe_protocol(
        [
            ["", "switch", "p1a: Tyranitar", "Tyranitar, L50, M", "100/100"],
            ["", "switch", "p1b: Sneasler", "Sneasler, L50, M", "100/100"],
            ["", "-weather", "Sandstorm", "[from] ability: Sand Stream", "[of] p1a: Tyranitar"],
            ["", "move", "p1b: Sneasler", "Fake Out", "p2a: Pelipper"],
        ]
    )
    battle = SimpleNamespace(team={})
    items, abilities, moves, revealed = _our_public_knowledge(battle, packed, memory=mem)
    # Tyranitar: revealed + Sand Stream known from weather line, item still hidden.
    assert revealed[0] is True
    assert abilities[0] == "sandstream"
    assert items[0] is None
    # Sneasler: revealed + Fake Out known, Focus Sash & Unburden still hidden (never leaked!).
    assert revealed[1] is True
    assert moves[1] == ["fakeout"]
    assert items[1] is None
    assert abilities[1] is None
    # Gholdengo: unrevealed on bench, single-ability Good as Gold known, Life Orb hidden.
    assert revealed[2] is False
    assert abilities[2] == "goodasgold"
    assert items[2] is None
    # Incineroar: unrevealed on bench, Safety Goggles & Intimidate hidden.
    assert revealed[3] is False
    assert items[3] is None
    assert abilities[3] is None


def test_train_rust_vec_lr_scaling_decay_groups_and_ema_pfsp() -> None:
    """Pure-PyTorch trainer invariants: width-scaled LR, decay groups, and PFSP EMA."""
    pytest.importorskip("torch")
    from torch import nn

    selfplay_dir = str(Path(__file__).resolve().parents[1] / "selfplay")
    if selfplay_dir not in sys.path:
        sys.path.insert(0, selfplay_dir)
    import train_rust_vec as trv

    # Inverse width/FFN LR scaling + explicit override.
    assert trv.resolve_learning_rate(None, width=192, ffn_mult=2, is_warm_start=False) == pytest.approx(1e-4)
    assert trv.resolve_learning_rate(None, width=256, ffn_mult=3, is_warm_start=False) == pytest.approx(5e-5)
    assert trv.resolve_learning_rate(None, width=192, ffn_mult=2, is_warm_start=True) == pytest.approx(3e-5)
    assert trv.resolve_learning_rate(None, width=256, ffn_mult=3, is_warm_start=True) < 2.5e-5
    assert trv.resolve_learning_rate(4.2e-5, width=256, ffn_mult=3, is_warm_start=False) == pytest.approx(4.2e-5)

    # Embeddings, LayerNorm, and biases must get 0 weight decay; Linear weights keep decay.
    class _ToyNet(nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.emb = nn.Embedding(8, 16)
            self.norm = nn.LayerNorm(16)
            self.proj = nn.Linear(16, 4)

    net = _ToyNet()
    opt = trv.build_optimizer(net, lr=1e-4, weight_decay=1e-2)
    assert len(opt.param_groups) == 2
    assert opt.param_groups[0]["weight_decay"] == 1e-2
    assert opt.param_groups[1]["weight_decay"] == 0.0
    decay_ids = {id(p) for p in opt.param_groups[0]["params"]}
    no_decay_ids = {id(p) for p in opt.param_groups[1]["params"]}
    assert id(net.proj.weight) in decay_ids
    assert id(net.proj.bias) in no_decay_ids
    assert id(net.emb.weight) in no_decay_ids
    assert id(net.norm.weight) in no_decay_ids

    # PFSP EMA window caps effective history and responds to improvement.
    snap = trv.Snapshot(0, Path("dummy.pt"))
    for _ in range(300):
        snap.record_game(0.0)
    assert snap.games <= 200.1
    for _ in range(200):
        snap.record_game(1.0)
    assert snap.priority < 0.25


def test_expand_dex_embeddings_preserves_outputs_and_combat_physics_cues() -> None:
    """Expanding appended dex IDs is bit-exact for old boards; Reg M-D physics cues match."""
    torch = pytest.importorskip("torch")
    from vgc.rl.rust_policy import (
        RICH_GLOBAL_DIM,
        RICH_OBS_SIZE,
        RustFactoredPolicy,
        champions_dex_sizes,
        expand_dex_embeddings,
    )

    base_dex = champions_dex_sizes()
    smaller_dex = {**base_dex, "abilities": base_dex["abilities"] - 1}
    torch.manual_seed(7)
    src = RustFactoredPolicy(width=64, layers=1, dex_sizes=smaller_dex, policy_version=4).eval()
    dst = expand_dex_embeddings(src, target_dex_sizes=base_dex)
    assert dst.dex_sizes == base_dex

    obs = torch.zeros((2, RICH_OBS_SIZE), dtype=torch.float32)
    # Populate valid non-new IDs across slots.
    for s in range(12):
        off = s * 95
        obs[:, off + 0] = float((s % 10) + 1)  # species
        obs[:, off + 1] = float(src._choiceband_id)
        obs[:, off + 2] = float(src._guts_id)
        obs[:, off + 3] = float((s % 2) + 1) if s in (0, 1, 6, 7) else 0.0
        obs[:, off + 4] = 1.0  # move0
        obs[:, off + 8] = 1.0  # present
        obs[:, off + 23:off + 27] = 0.0

    with torch.no_grad():
        s_enc = src.encode_board(obs)
        d_enc = dst.encode_board(obs)
        s_a0 = src.slot0_logits(s_enc)
        d_a0 = dst.slot0_logits(d_enc)
        a0 = torch.zeros((2,), dtype=torch.long)
        s_a1 = src.slot1_logits(s_enc, a0)
        d_a1 = dst.slot1_logits(d_enc, a0)
        s_p = src.preview_logits(s_enc)
        d_p = dst.preview_logits(d_enc)
        s_v, _ = src.value_from_context(s_enc.context)
        d_v, _ = dst.value_from_context(d_enc.context)
    assert torch.allclose(s_a0, d_a0, atol=1e-6)
    assert torch.allclose(s_a1, d_a1, atol=1e-6)
    assert torch.allclose(s_p, d_p, atol=1e-6)
    assert torch.allclose(s_v, d_v, atol=1e-6)

    # Check Reg M-D combat physics multipliers (Choice Band, Choice Specs, Assault Vest, Toxic Boost).
    mons = torch.zeros((1, 12, 95), dtype=torch.float32)
    mons[:, :, 8] = 1.0
    glob = torch.zeros((1, RICH_GLOBAL_DIM), dtype=torch.float32)
    it = torch.zeros((1, 12), dtype=torch.long)
    ab = torch.zeros((1, 12), dtype=torch.long)
    act = torch.zeros((1, 12), dtype=torch.long)
    act[:, 0] = 1
    it[:, 0] = dst._choiceband_id
    it[:, 1] = dst._choicespecs_id
    it[:, 2] = dst._assaultvest_id
    ab[:, 3] = dst._toxicboost_id
    mons[:, 3, 19] = 1.0  # psn

    phys = dst._compute_combat_physics(mons, glob, it, ab, act)
    assert phys[0, 0, 0].item() == pytest.approx(1.5 / 4.0)
    assert phys[0, 1, 1].item() == pytest.approx(1.5 / 4.0)
    assert phys[0, 2, 3].item() == pytest.approx(1.5 / 4.0)
    assert phys[0, 3, 0].item() == pytest.approx(2.0 / 4.0)

    # Magic Room suppresses Choice Band / Specs / Assault Vest; Neutralizing Gas suppresses Toxic Boost.
    glob[:, 57] = 1.0
    ab[:, 6] = dst._neutralizinggas_id
    act[:, 6] = 1
    phys_suppressed = dst._compute_combat_physics(mons, glob, it, ab, act)
    assert phys_suppressed[0, 0, 0].item() == pytest.approx(1.0 / 4.0)
    assert phys_suppressed[0, 1, 1].item() == pytest.approx(1.0 / 4.0)
    assert phys_suppressed[0, 2, 3].item() == pytest.approx(1.0 / 4.0)
    assert phys_suppressed[0, 3, 0].item() == pytest.approx(1.0 / 4.0)


def test_load_rust_policy_auto_expands_dex_embeddings(tmp_path: Path) -> None:
    """Loading a checkpoint with smaller dex_sizes auto-expands cleanly when pikapro grows."""
    torch = pytest.importorskip("torch")
    from vgc.rl.rust_policy import (
        RICH_OBS_SIZE,
        RustFactoredPolicy,
        champions_dex_sizes,
        load_rust_policy,
        save_rust_policy,
    )

    base_dex = champions_dex_sizes()
    smaller_dex = {**base_dex, "abilities": base_dex["abilities"] - 1}
    torch.manual_seed(11)
    src = RustFactoredPolicy(width=64, layers=1, dex_sizes=smaller_dex, policy_version=4).eval()
    ckpt_path = save_rust_policy(tmp_path / "smaller_dex.pt", src)

    unexpanded = load_rust_policy(ckpt_path, device="cpu", auto_expand_dex=False)
    assert unexpanded.dex_sizes["abilities"] == base_dex["abilities"] - 1

    loaded = load_rust_policy(ckpt_path, device="cpu")
    assert loaded.dex_sizes == base_dex
    assert loaded.ability_emb.weight.shape[0] == base_dex["abilities"] + 2
    assert float(loaded.ability_emb.weight[base_dex["abilities"]].abs().max()) == 0.0

    obs = torch.zeros((2, RICH_OBS_SIZE), dtype=torch.float32)
    for s in range(12):
        off = s * 95
        obs[:, off + 0] = float((s % 10) + 1)
        obs[:, off + 1] = float(src._choiceband_id)
        obs[:, off + 2] = float(src._guts_id)
        obs[:, off + 3] = float((s % 2) + 1) if s in (0, 1, 6, 7) else 0.0
        obs[:, off + 4] = 1.0
        obs[:, off + 8] = 1.0

    with torch.no_grad():
        u_enc = unexpanded.encode_board(obs)
        l_enc = loaded.encode_board(obs)
        a0 = torch.zeros((2,), dtype=torch.long)
        assert torch.allclose(unexpanded.slot0_logits(u_enc), loaded.slot0_logits(l_enc), atol=1e-6)
        assert torch.allclose(unexpanded.slot1_logits(u_enc, a0), loaded.slot1_logits(l_enc, a0), atol=1e-6)
        assert torch.allclose(unexpanded.preview_logits(u_enc), loaded.preview_logits(l_enc), atol=1e-6)
        u_v, _ = unexpanded.value_from_context(u_enc.context)
        l_v, _ = loaded.value_from_context(l_enc.context)
        assert torch.allclose(u_v, l_v, atol=1e-6)


def test_train_rust_vec_align_dex_sizes_expands_warm_start_checkpoint() -> None:
    """Warm-starting an older checkpoint in train_rust_vec aligns abilities to pikapro 0.3.0."""
    torch = pytest.importorskip("torch")
    from vgc.rl.rust_policy import RustFactoredPolicy, champions_dex_sizes

    selfplay_dir = str(Path(__file__).resolve().parents[1] / "selfplay")
    if selfplay_dir not in sys.path:
        sys.path.insert(0, selfplay_dir)
    import train_rust_vec as trv

    target_dex = champions_dex_sizes()
    old_dex = {**target_dex, "abilities": target_dex["abilities"] - 1}
    torch.manual_seed(11)
    old_model = RustFactoredPolicy(width=64, layers=1, dex_sizes=old_dex, policy_version=4).eval()
    aligned = trv._align_dex_sizes(old_model, "cpu")
    assert aligned.dex_sizes == target_dex
    assert aligned.ability_emb.num_embeddings == target_dex["abilities"] + 2
