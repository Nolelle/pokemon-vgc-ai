"""Preserve public observations, sampled ability alternatives and form legality."""

from types import SimpleNamespace

import pytest

from offline import arena_md_ability as candidate
from vgc.rl.ability_fallback import modal_ability


def priors():
    return {
        "species": {
            "indeedee": {"abilities": {"psychicsurge": 1000, "innerfocus": 2000}},
            "indeedeef": {"abilities": {"synchronize": 15, "innerfocus": 200}},
        }
    }


def test_legal_form_specific_evidence_precedes_base():
    p = priors()
    assert modal_ability("indeedeef", p) == "synchronize"
    del p["species"]["indeedeef"]
    assert modal_ability("indeedeef", p) == "psychicsurge"
    assert modal_ability("indeedeef", {}) is None


@pytest.mark.parametrize(
    "known,assigned,expected",
    [
        ("", "", "synchronize"),
        ("owntempo", "psychicsurge", "owntempo"),
        ("", "psychicsurge", "psychicsurge"),
    ],
)
def test_unknown_only(monkeypatch, known, assigned, expected):
    mon = SimpleNamespace(species="indeedeef", ability=known)
    battle = SimpleNamespace(teampreview_opponent_team=[mon], opponent_team={})
    monkeypatch.setattr(candidate, "set_priors_for", lambda _: priors())
    monkeypatch.setattr(
        candidate.live_mirror,
        "_opponent_sets",
        lambda *args: [dict(species="indeedeef", ability=known or assigned or "owntempo")],
    )
    result = candidate.fill_abilities(
        battle,
        SimpleNamespace(use_set_priors=True),
        set_assignments={"indeedee": {"ability": assigned}},
    )
    assert result[0]["ability"] == expected
