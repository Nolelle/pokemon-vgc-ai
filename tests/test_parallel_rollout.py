"""Guards for the fast V5 training path: same games for any worker count, same network maths."""

import json
from pathlib import Path

import pytest
import torch

pytest.importorskip("pikapro")

from selfplay import parallel_rollout  # noqa: E402
from vgc.rl.rust_policy import RustFactoredPolicy, broadcast_dim, sum_dim  # noqa: E402
from vgc.rl.v5_campaign import CampaignPolicy  # noqa: E402

PROJECT = Path(__file__).resolve().parents[1]


def tiny():
    torch.manual_seed(5)
    return CampaignPolicy(RustFactoredPolicy(width=32, layers=1, policy_version=4), "v5").eval()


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
    monkeypatch.setattr(parallel_rollout, "_STATE", dict(models=(tiny(), tiny())))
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


def test_lean_encoder_matches_the_standard_one():
    encoder = tiny().base.board
    x = torch.randn(9, 13, 32)
    with torch.no_grad():
        torch.testing.assert_close(parallel_rollout.LeanEncoder(encoder)(x), encoder(x))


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
            got = tiny()
            shared = shared_update.update(
                got, optimizer(got), collector, rows, preview, 3, "cpu", gpu_share=share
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
