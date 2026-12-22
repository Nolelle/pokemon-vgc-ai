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
