"""Check that wider search and its telemetry stay on the candidate side."""

from types import SimpleNamespace

import pytest

from offline import arena_md_width as width


@pytest.mark.parametrize(
    ("mode", "leg", "candidate_side"),
    [("general", 0, "p2"), ("general", 1, "p1"), ("ladder", 0, "p2"), ("ladder", 1, None)],
)
@pytest.mark.parametrize("candidate_seeds", [None, 6])
def test_candidate_search_dispatch(monkeypatch, mode, leg, candidate_side, candidate_seeds):
    pytest.importorskip("torch")
    pytest.importorskip("pikapro")
    from vgc.rl import rust_search

    candidate, baseline = object(), object()
    settings = dict(own_limit=0, opp_limit=12, budget=8.0, strategy="rank")
    if candidate_seeds is not None:
        settings["seeds"] = candidate_seeds
    wide_audit = dict(timeout=True, stages=[{"width": 10, "rows": 8, "cols": [10, 10]}])
    widened = []

    def original(battle, team, policy, **kwargs):
        assert kwargs["seeds"] == 2
        return None, {}

    def search_wide(battle, team, policy, **kwargs):
        assert policy is candidate
        assert kwargs == {"seeds": 2, "actions": 8, "mirror": None, "seed": 7, **settings}
        widened.append(battle.side)
        return None, {"wide": wide_audit}

    def battle(worker, name, teams, policies, space, battle_seed, rng_seed, cfg):
        for side in ("p1", "p2"):
            rust_search.search_public_rust(
                SimpleNamespace(turn=3, side=side),
                teams[side],
                policies[side],
                seeds=cfg["seeds"],
                actions=cfg["actions"],
                mirror=None,
                seed=7,
            )
        return dict(winner=1, turns=3, preview_s={}, by_side={"p1": [0.1], "p2": [0.2]})

    monkeypatch.setattr(rust_search, "search_public_rust", original)
    monkeypatch.setattr(width.arena.waves, "_play_game", battle)
    monkeypatch.setattr(width.arena.waves, "SEARCH", {**width.arena.waves.SEARCH, "seeds": 2})
    result = width.play_width_leg(
        None,
        None,
        ["partner", "opponent"],
        "ladder",
        [candidate, baseline],
        dict(seat=1, partner=0, opponent=1, seed=[1, 2, 3, 4], rng=5),
        leg,
        mode,
        "width",
        None,
        play_leg=width.arena.play_leg,
        search_wide=search_wide,
        settings=settings,
    )
    assert widened == ([candidate_side] if candidate_side else [])
    assert result["wide_decisions"] == (
        [dict(turn=3, elapsed_s={"p1": 0.1, "p2": 0.2}[candidate_side], wide=wide_audit)]
        if candidate_side
        else []
    )
    assert rust_search.search_public_rust is original


def test_width_counts_use_only_complete_pairs():
    timeout = dict(timeout=True, new_pick=True, stages=[{"width": 10}, {"width": 12}])
    decisions = [{"wide": timeout}, {"wide": None}]
    records = [
        dict(id=0, leg=0, wide_decisions=decisions),
        dict(id=0, leg=1, wide_decisions=[{"wide": {"stages": []}}]),
        dict(id=1, leg=0, wide_decisions=decisions),
        dict(id=1, leg=1, error="interrupted"),
    ]
    assert width.width_counts(records) == dict(
        candidate_decisions=3,
        wide_audits=2,
        timeouts=1,
        changed_choices=1,
        last_completed_width={"12": 1, "baseline": 1},
    )
