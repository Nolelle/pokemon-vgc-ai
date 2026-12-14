"""Check that the arena applies a search rule only to the intended player."""

import hashlib
import json
from contextlib import contextmanager

import pytest

from offline import arena_md_search as arena


@pytest.mark.parametrize(
    ("mode", "leg", "candidate_side"),
    [("general", 0, "p2"), ("general", 1, "p1"), ("ladder", 0, "p2"), ("ladder", 1, None)],
)
def test_arena_swaps_only_the_search_rule(monkeypatch, mode, leg, candidate_side):
    pytest.importorskip("torch")
    pytest.importorskip("pikapro")
    from vgc.rl import rust_search

    candidate, baseline = object(), object()
    active = []
    calls = []

    @contextmanager
    def rule(policy, mirror, *, actions, variant, seed):
        assert policy is candidate
        assert actions == 8
        assert variant == "a2"
        assert seed == 123
        active.append(mirror)
        try:
            yield
        finally:
            active.pop()

    def original_search(battle, team, policy, *, actions, mirror, seed):
        assert battle == mirror
        assert bool(active) == (battle == candidate_side)
        assert policy is (candidate if active else baseline)
        calls.append(battle)

    job = dict(seat=1, partner=0, opponent=1, seed=[1, 2, 3, 4], rng=5)

    def battle(worker, name, teams, policies, space, battle_seed, rng_seed, cfg):
        assert teams == {"p1": "opponent", "p2": "ladder" if mode == "ladder" else "partner"}
        assert (battle_seed, rng_seed) == (job["seed"], job["rng"])
        assert cfg["strict"]
        for side in ("p1", "p2"):
            rust_search.search_public_rust(
                side, teams[side], policies[side], actions=cfg["actions"], mirror=side, seed=123
            )
        return dict(winner=1, turns=1, preview_s={}, by_side={"p1": [0.1], "p2": [0.2]})

    monkeypatch.setattr(rust_search, "search_public_rust", original_search)
    monkeypatch.setattr(arena.waves, "_play_game", battle)
    result = arena.play_leg(
        None,
        None,
        ["partner", "opponent"],
        "ladder",
        [candidate, baseline],
        job,
        leg,
        mode,
        "a2",
        rule,
    )
    assert calls == ["p1", "p2"]
    assert result["score"] == 1
    assert result["candidate"] == {None: [], "p1": [0.1], "p2": [0.2]}[candidate_side]
    assert rust_search.search_public_rust is original_search


def test_arena_rejects_expanded_manifest_pointing_into_final(tmp_path, monkeypatch):
    monkeypatch.setattr(arena.waves, "POOL", tmp_path)
    manifest = json.dumps([{"file": "final/unused.txt"}])
    (tmp_path / "expanded_manifest.json").write_text(manifest)
    (tmp_path / "audit.json").write_text(
        json.dumps(
            {
                "pools": {
                    "expanded": {"manifest_sha256": hashlib.sha256(manifest.encode()).hexdigest()}
                }
            }
        )
    )
    with pytest.raises(ValueError, match="Team outside the expanded pool"):
        arena.load_expanded()
