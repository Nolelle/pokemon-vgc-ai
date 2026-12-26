"""Guards for the fast V5 training path: same games for any worker count, same network maths."""

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("pikapro")

from selfplay import fast_policy, parallel_rollout  # noqa: E402
from selfplay.flat_optimizer import Flat  # noqa: E402
from vgc.rl.rust_policy import RustFactoredPolicy, broadcast_dim, sum_dim  # noqa: E402
from vgc.rl.v5_campaign import CampaignPolicy  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]


DEVICES = ["cpu"] + ["mps"] * torch.backends.mps.is_available()


def tiny():
    torch.manual_seed(5)
    # Width 64 gives heads of 16 numbers, the smallest that `fast_attention` handles itself.
    return CampaignPolicy(RustFactoredPolicy(width=64, layers=2, policy_version=4), "v5").eval()


def packed_teams():
    manifest = PROJECT / "data/selfplay/v4g_regmd_weighted_manifest.json"
    if not manifest.exists():
        pytest.skip("local self-play team pool is not available")
    rows = json.loads(manifest.read_text())[:6]
    return [((manifest.parent / r["file"]).read_text().strip(), 1) for r in rows]


def test_shards_are_even_and_complete():
    for count in (2, 8, 200, 208, 256):
        sizes = parallel_rollout.shard_sizes(count)
        assert sum(sizes) == count
        assert all(n % 2 == 0 and n > 0 for n in sizes)


def test_worker_count_never_changes_the_games():
    pool = packed_teams()
    batches = []
    for workers in (1, 3):
        with parallel_rollout.ParallelCollector(tiny, pool, workers) as collector:
            collector.set_opponent(tiny())
            batches.append([collector.collect(tiny(), 12, 7, league=x) for x in (False, True)])
    for one, three in zip(*batches, strict=True):
        for a, b in zip(one, three, strict=True):
            assert a.keys() == b.keys()
            assert all(torch.equal(a[k], b[k]) for k in a)
    rows, _ = batches[0][1]
    assert set(rows["game"].tolist()) == set(range(12))


@pytest.mark.parametrize("league", [False, True])
def test_our_team_always_sits_with_the_learner(monkeypatch, league):
    pool = packed_teams()
    own = (PROJECT / "teams/md_ladder_01.packed.txt").read_text().strip()
    played = []
    battle = parallel_rollout.pikapro.Battle

    def recorded(format_id, teams, **kwargs):
        played.append(teams)
        return battle(format_id, teams, **kwargs)

    monkeypatch.setattr(parallel_rollout.pikapro, "Battle", recorded)
    quick = tuple(fast_policy.speed_up(tiny()) for _ in range(2))
    monkeypatch.setattr(parallel_rollout, "_STATE", dict(models=quick))
    parallel_rollout._STATE.update(pool=pool, own=own)
    rows, preview = parallel_rollout._play(8, 7, league)
    assert len(played) == 8
    foes = {t for t, _ in pool}
    for game, pair in enumerate(played):
        assert pair[game % 2] == own
        assert pair[1 - game % 2] in foes
    assert len({pair[1 - g % 2] for g, pair in enumerate(played)}) > 1
    if league:  # only our side is learned from
        assert (rows["side"] == rows["game"] % 2).all()
        assert (preview["side"] == preview["game"] % 2).all()
    else:
        assert set(preview["obs"].shape[:1]) == {16}
    # The plain pool must come back for the next batch.
    played.clear()
    parallel_rollout._STATE["own"] = None
    parallel_rollout._play(2, 7, league)
    assert all(set(pair) <= foes for pair in played)


@pytest.mark.parametrize("league", [False, True])
def test_fast_rollout_plays_exactly_the_games_of_the_original(league):
    from selfplay.fast_rollout import collect
    from selfplay.v5_league_rollout import collect as original

    pool, learner = packed_teams(), fast_policy.speed_up(tiny())
    for kind in ("history", "board only") if league else (None,):
        foe = fast_policy.speed_up(tiny()) if league else None
        foe = foe.base if kind == "board only" else foe
        want = original(learner, pool, 10, 7, "cpu", opponent=foe)
        got = collect(learner, pool, 10, 7, base=learner.base, opponent=foe)
        for a, b in zip(got, want, strict=True):
            assert all(torch.equal(a[k], b[k]) for k in b)
            for k, v in fast_policy.prepare(learner.base, b["obs"]).items():
                assert torch.equal(a[k], v), k


def test_lean_encoder_matches_the_standard_one():
    encoder = tiny().base.board
    x = torch.randn(9, 13, 64)
    with torch.no_grad():
        torch.testing.assert_close(fast_policy.LeanEncoder(encoder)(x), encoder(x))


@pytest.fixture(scope="module")
def batch():
    with parallel_rollout.ParallelCollector(tiny, packed_teams(), 2) as collector:
        return collector.collect(tiny(), 20, 11, league=False)


def heads(model, obs, actions, preview):
    enc, start = model.encode_board(obs), model.encode_board(preview)
    outputs = (
        model.value_from_context(enc.context)[1],
        model.order_logits(enc),
        model.slot0_logits(enc),
        model.slot1_logits(enc, actions[:, 0]),
        model.preview_logits(start),
    )
    return [torch.where(x.isfinite(), x, 0) for x in outputs]


@pytest.mark.parametrize("device", DEVICES)
def test_fast_policy_gives_the_same_results_and_gradients(batch, device):
    rows, preview = batch
    inputs = [x[:96].to(device) for x in (rows["obs"], rows["actions"], preview["obs"])]
    results = []
    for change in (lambda m: m, fast_policy.speed_up):
        model = change(tiny().to(device))
        out = heads(model, *inputs)
        rng = torch.Generator().manual_seed(1)
        loss = sum((x * torch.randn(x.shape, generator=rng).to(device)).mean() for x in out)
        loss.backward()
        grads = {k: p.grad for k, p in model.named_parameters() if p.grad is not None}
        results.append((out, grads))
    (want, want_grads), (got, got_grads) = results
    for a, b in zip(got, want, strict=True):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)
    whole = torch.cat([g.flatten() for g in want_grads.values()]).norm()
    for name, grad in want_grads.items():
        assert (got_grads[name] - grad).norm() <= 1e-4 * whole, name


@pytest.mark.skipif("mps" not in DEVICES, reason="needs Apple Metal")
def test_metal_player_matches_the_cpu(batch):
    from selfplay.metal_player import MetalPlayer

    rows, _ = batch
    obs, first = rows["obs"][:45], rows["actions"][:45, 0]
    fast = fast_policy.speed_up(tiny().to("mps"))
    results = []
    with torch.no_grad():
        for model in (tiny(), MetalPlayer(fast)):
            enc = model.encode_board(obs)
            value = model.value_from_context(enc.context)[0]
            results.append((value, model.slot0_logits(enc), model.slot1_logits(enc, first)))
    for a, b in zip(*results, strict=True):
        assert a.device.type == b.device.type == "cpu"
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize("device", DEVICES)
def test_flat_optimizer_matches_adamw_and_shares_its_checkpoints(device):
    def make():
        model = tiny().to(device)
        base = set(model.base.parameters())
        rest = [p for p in model.parameters() if p not in base]
        groups = [dict(params=model.base.parameters(), lr=1e-3), dict(params=rest, lr=1e-2)]
        return model, torch.optim.AdamW(groups, fused=True)

    def give(model, seed):
        rng = torch.Generator().manual_seed(seed)
        for p in model.parameters():
            grad = torch.randn(p.shape, generator=rng).to(device)
            p.grad = grad if p.grad is None else p.grad.copy_(grad)

    want, plain = make()
    got, inner = make()
    flat = Flat(got, inner)
    for step in range(4):
        if step == 2:  # stop, and go on in a fresh model from PyTorch's own kind of checkpoint
            saved = got.state_dict(), flat.state_dict()
            got, inner = make()
            got.load_state_dict(saved[0])
            inner.load_state_dict(saved[1])
            flat = Flat(got, inner)
        give(want, step)
        give(got, step)
        plain.step()
        flat.step()
    for a, b in zip(got.parameters(), want.parameters(), strict=True):
        torch.testing.assert_close(a, b, atol=1e-6, rtol=1e-5)


def test_split_rows_covers_every_row():
    from selfplay.shared_update import split_rows

    for count in (7, 64, 229, 465, 700):
        for preview in (3, 25, 50):
            for helpers in (1, 2, 5):
                for share in (0.0, 0.5, 0.75, 1.0):
                    gpu, loads = split_rows(count, preview, helpers, share)
                    assert gpu % 64 == 0 and gpu + sum(loads) == count
                    assert len(loads) == helpers and min(loads) >= 0


@pytest.mark.parametrize("league", [False, True])
def test_shared_update_matches_the_single_device_one(league):
    from selfplay import shared_update, train_v53

    # Plain SGD moves each weight by its gradient; Adam would inflate rounding in tiny gradients.
    def optimizer(model):
        return torch.optim.SGD(model.parameters(), lr=0.01)

    with parallel_rollout.ParallelCollector(tiny, packed_teams(), 2) as collector:
        collector.set_opponent(tiny())
        rows, preview = collector.collect(tiny(), 40, 7, league=league)
        want = tiny()
        stats = train_v53.update(want, optimizer(want), "v53", rows, preview, 3, "cpu")
        start = dict(tiny().named_parameters())
        for share in (0.0, 0.6):
            got = fast_policy.speed_up(tiny())
            shared = shared_update.update(
                got, Flat(got, optimizer(got)), collector, rows, preview, 3, "cpu", gpu_share=share
            )
            assert shared == pytest.approx(stats, rel=1e-3, abs=1e-5)
            for (name, a), b in zip(got.named_parameters(), want.parameters(), strict=True):
                moved = (b - start[name]).norm()
                assert (a - b).norm() <= 1e-3 * moved + 1e-6, name


def test_big_run_config_rejects_unknown_opponents(tmp_path):
    from selfplay.train_v5_big import read_config

    for name in ("start.pt", "team.txt", "pool.json"):
        (tmp_path / name).write_text(name)
    good = dict(
        start=str(tmp_path / "start.pt"),
        team=str(tmp_path / "team.txt"),
        pool=str(tmp_path / "pool.json"),
        opponents={"champion": None},
        mix=["self", "recent", "champion"],
    )
    path = tmp_path / "config.json"
    path.write_text(json.dumps(good))
    pinned = read_config(path)["sha256"]
    (tmp_path / "team.txt").write_text("another team")
    assert read_config(path)["sha256"] != pinned
    for bad in (
        {**good, "mix": ["rival"]},
        {**good, "mix": []},
        {**good, "opponents": {"self": None}},
        {k: v for k, v in good.items() if k != "team"},
    ):
        path.write_text(json.dumps(bad))
        with pytest.raises(ValueError):
            read_config(path)


@pytest.mark.skipif(not torch.backends.mps.is_available(), reason="needs Apple Metal")
def test_metal_reductions_match_the_plain_ones():
    x = torch.randn(4, 3, 90, 8)
    for dim in (1, 2, -2):
        got = sum_dim(x.to("mps"), dim).cpu()
        torch.testing.assert_close(got, x.sum(dim), atol=1e-5, rtol=1e-5)
    grads = []
    for device in ("cpu", "mps"):
        y = x[:, 0].to(device).detach().requires_grad_(True)
        z = broadcast_dim(y, 1, 5)
        (z * torch.arange(z.numel(), device=device).view_as(z) / z.numel()).sum().backward()
        grads.append(y.grad.cpu())
    torch.testing.assert_close(*grads, atol=1e-5, rtol=1e-5)
