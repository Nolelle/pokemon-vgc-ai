"""Critical evidence boundaries for the paired public history experiment."""

from types import SimpleNamespace

import pytest
import torch

from offline.arena_md_opening import opening_search
from offline.arena_v5_direct import paired_games, summarize
from offline.check_v4_information_aliases import FOE_TEAM, OWN_TEAM, leads
from offline.evaluate_md_waves import CHAMP
from selfplay.v5_rollouts import MANIFEST, pools, roster
from vgc.rl.history_adapter import HistoryAdapter
from vgc.rl.public_history import PublicHistory
from vgc.rl.rust_policy import load_rust_policy


@pytest.fixture(scope="module")
def base():
    if not CHAMP.exists():
        pytest.skip("Local reference checkpoint required")
    old = torch.get_num_threads()
    torch.set_num_threads(1)
    yield load_rust_policy(CHAMP).requires_grad_(False)
    torch.set_num_threads(old)


def test_split_keeps_permutations_and_forms_together():
    if not MANIFEST.exists():
        pytest.skip("Local training manifest required")
    data = pools()
    a, b = [{roster(t) for t, _ in data[k]} for k in ("train", "test")]
    assert a and b and a.isdisjoint(b)


def test_zero_initialization_and_masked_control(base, tmp_path):
    b = leads(OWN_TEAM, FOE_TEAM)
    b.submit(0, "move 2, move 1")
    b.submit(1, "move 1 2, move 1")
    h = PublicHistory()
    h.observe(b.log("p1"))
    obs = b.encode_rich(0)
    x = torch.from_numpy(h.encode(obs, 0)[None])
    enc = base.encode_board(torch.from_numpy(obs[None]))
    assert x[:, 1208:].abs().sum() > 0
    for history in (True, False):
        model = HistoryAdapter(base.width, history=history)
        result = model(base, enc, x)
        assert torch.equal(result.context, enc.context)
        with torch.no_grad():
            model.delta[-1].weight.fill_(0.01)
        blank = x.clone()
        blank[:, 1208:] = 0
        same = torch.equal(model(base, enc, x).context, model(base, enc, blank).context)
        assert same != history
        model.save(tmp_path / "model.pt", "base", "schema")
        with pytest.raises(ValueError):
            HistoryAdapter.load(tmp_path / "model.pt", "wrong", "schema")
        with pytest.raises(ValueError):
            model(base, enc, x[:, :1208])


def test_same_policy_pairs_split(base):
    rows = paired_games(base, [None, None], [OWN_TEAM, FOE_TEAM], [(0, 1), (1, 0)], 121200)
    assert all(a == b for a, b in (r["winners"] for r in rows))
    assert summarize(rows)["score"] == 0.5


@pytest.mark.parametrize("lost", [None, "p1", "p2"])
def test_depth_uses_only_public_faints(monkeypatch, lost):
    def capture(*args, **kwargs):
        return kwargs["rollout_turns"], {}

    monkeypatch.setattr("offline.arena_md_opening.search_public_rust", capture)
    mem = SimpleNamespace(faint_count=lambda role: int(role == lost))
    result, _ = opening_search(None, None, None, memory=mem)
    assert result == (2 if lost is None else 1)


def test_leaf_projection_is_exact_masked_control(base):
    from offline.arena_md_value import calibrated_values

    b = leads(OWN_TEAM, FOE_TEAM)
    x = torch.from_numpy(b.encode_rich(0)[None])
    enc = base.encode_board(x)
    control = HistoryAdapter(base.width, history=False)
    with torch.no_grad():
        control.delta[-1].weight.normal_(std=0.01)
    augmented = torch.cat((x, torch.zeros(1, 217)), 1)
    expected = base.value_from_context(control(base, enc, augmented).context)[0]
    torch.testing.assert_close(
        torch.from_numpy(calibrated_values(base, control, x.numpy())), expected
    )
    with pytest.raises(ValueError):
        calibrated_values(base, HistoryAdapter(base.width, history=True), x.numpy())
