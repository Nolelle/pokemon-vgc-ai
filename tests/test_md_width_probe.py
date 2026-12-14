import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

from offline import md_width_probe as probe


def test_width_probe_resumes_pinned_sample_and_scores_final_columns(tmp_path, monkeypatch, capsys):
    audit = probe.audit
    ladder = tmp_path / "ladder.jsonl"
    journal = tmp_path / "width.jsonl"
    checkpoint = tmp_path / "checkpoint.pt"
    checkpoint.write_bytes(b"fixture")
    inputs = {}
    for name in ("a", "b", "c"):
        path = tmp_path / f"{name}.json"
        path.write_text(
            json.dumps(
                {
                    "battle_tag": name,
                    "decisions": [
                        {"phase": "team_preview", "turn": 0},
                        {"phase": "move", "turn": 1},
                        {"phase": "move", "turn": 1},
                        {"phase": "move", "turn": 2},
                    ],
                }
            )
        )
        inputs[name] = {
            "battle_tag": name,
            "session_id": "fixture",
            "state_replay_path": str(path),
            "won": name != "b",
        }
    ladder.write_text("".join(json.dumps(row) + "\n" for row in inputs.values()))
    monkeypatch.setattr(audit, "source_identity", lambda: {"commit": "fixture"})
    monkeypatch.setattr(audit, "load_rust_policy", lambda *args, **kwargs: None)
    monkeypatch.setattr(audit, "summarize", lambda rows, _: {"decisions": len(rows)})
    monkeypatch.setattr(probe, "peak_rss_bytes", lambda: 12345)
    root = object()

    class Mirror:
        def __init__(self, *_):
            self.built = [(root, 1.0)]

        def close(self):
            pass

    base = SimpleNamespace(opponent_actions=(("move 1",),), opponent_probabilities=((1.0,),))
    wide = SimpleNamespace(
        opponent_actions=(("move 1", "switch 3"),), opponent_probabilities=((0.6, 0.4),)
    )
    calls = []

    def search(*args, **kwargs):
        calls.append(
            {name: kwargs[name] for name in ("own_limit", "opp_limit", "strategy", "budget")}
        )
        assert (
            audit.search.search_sampled_worlds(None, [SimpleNamespace(state=root, weight=1)])
            is base
        )
        return wide, {"wide": {"timeout": False, "new_pick": True, "stages": [{"width": 12}]}}

    def analyze(args):
        _, _, _, worlds, _ = audit.reproduce_search(None, None, None, None, args, args.seed)
        assert len(worlds) == 1
        assert worlds[0].root is root and worlds[0].weight == 1.0
        assert worlds[0].columns == ("move 1", "switch 3")
        assert worlds[0].probabilities == (0.6, 0.4)
        return {"status": "ok"}

    def audit_game(bundle, trace, pending, policy, args, emit):
        assert bundle["decisions"][0]["phase"] == "team_preview"
        assert list(pending) == [2]
        assert [row["phase"] for row in bundle["decisions"][1:]] == [
            "probe_unselected_move",
            "move",
            "probe_unselected_move",
        ]
        emit(pending[2] | audit.analyze_decision(args))

    monkeypatch.setattr(audit, "AuditMirror", Mirror)
    monkeypatch.setattr(audit.search, "search_sampled_worlds", lambda *_: base)
    monkeypatch.setattr(probe.md_wide_search, "search_wide", search)
    monkeypatch.setattr(audit, "audit_game", audit_game)
    monkeypatch.setattr(audit, "analyze_decision", analyze)
    args = [
        "md_width_probe.py",
        "--ladder-log",
        str(ladder),
        "--checkpoint",
        str(checkpoint),
        "--out",
        str(journal),
        "--sessions",
        "fixture",
        "--sample",
        "2",
        "--seed",
        "100",
        "--turn",
        "1",
        "--own-limit",
        "0",
        "--opp-limit",
        "16",
        "--budget",
        "0",
        "--strategy",
        "plans",
    ]
    monkeypatch.setattr(sys, "argv", [*args, "--limit", "1"])
    assert probe.main() == 0
    header, first = map(json.loads, journal.read_text().splitlines())
    experiment = header["source"]["experiment"]
    assert len(experiment["sample_decisions"]) == 2
    assert set(experiment["source_sha256"]) == {
        "md_width_probe.py",
        "md_wide_search.py",
        "md_wide_engine.py",
        "md_search_variants.py",
    }
    assert first["wide"]["stages"] == [{"width": 12}]
    assert first["wide"]["process_peak_rss_bytes"] == 12345
    assert first["wide"]["elapsed_ms"] >= 0
    assert json.loads(capsys.readouterr().out)["overall"]["wide"]["searches"] == 1

    monkeypatch.setattr(sys, "argv", args)
    assert probe.main() == 0
    new_header, repeated, second = map(json.loads, journal.read_text().splitlines())
    assert (header, first) == (new_header, repeated)
    assert {first["battle_tag"], second["battle_tag"]} == {
        row["battle_tag"] for row in experiment["sample_decisions"]
    }
    assert calls == [{"own_limit": 0, "opp_limit": 16, "budget": 0.0, "strategy": "plans"}] * 2
    assert json.loads(capsys.readouterr().out)["overall"]["wide"]["changed_picks"] == 2

    changed = Path(inputs[first["battle_tag"]]["state_replay_path"])
    changed.write_text(changed.read_text() + "\n")
    with pytest.raises(ValueError, match="settings or source changed"):
        probe.main()


def test_final_worlds_preserves_solver_fallback_and_rejects_world_count_drift():
    result = SimpleNamespace(opponent_actions=(), opponent_probabilities=())
    assert probe.final_worlds(result, []) == []
    with pytest.raises(ValueError, match="shorter"):
        probe.final_worlds(result, [probe.audit.SearchedWorld(None, 1.0, (), ())])
