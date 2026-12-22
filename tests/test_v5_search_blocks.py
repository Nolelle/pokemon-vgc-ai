from dataclasses import replace
import json

import pytest

from ladder import run_ladder
from ladder import v5_search_blocks as blocks


def test_opt_in_preserves_the_default_policy_and_rejects_other_search_settings():
    default = run_ladder.session_config()
    changed = run_ladder.session_config(rust_selective_blend=True)
    assert default.rust_selective_blend is False
    assert changed == replace(default, rust_selective_blend=True)
    valid = dict(blocks.SETTINGS, selective_blend=True)
    run_ladder.validate_selective_blend(valid)
    for key, value in (("mode", "mcts"), ("policy_mode", "rust"), ("worlds", 4),
                       ("actions", 4), ("seeds", 2), ("turn2_branch", 2),
                       ("iterations", 100)):
        with pytest.raises(ValueError, match="selective blend requires"):
            run_ladder.validate_selective_blend(dict(valid, **{key: value}))


def test_balanced_counterbalanced_schedule_resumes_partial_blocks(tmp_path):
    assert len(blocks.SCHEDULE) == 40
    assert blocks.SCHEDULE[:8] == ("original", "selective", "selective", "original") * 2
    assert blocks.SCHEDULE.count("original") == blocks.SCHEDULE.count("selective") == 20
    assert blocks.next_block(0) == ("original", 5)
    assert blocks.next_block(3) == ("original", 2)
    assert blocks.next_block(5) == ("selective", 5)
    assert blocks.next_block(198) == ("original", 2)
    assert blocks.next_block(200) is None
    original = blocks.command(tmp_path, tmp_path, tmp_path, "original", 5)
    selective = blocks.command(tmp_path, tmp_path, tmp_path, "selective", 5)
    assert selective[-1] == "--rust-selective-blend"
    assert [part.replace("/selective", "/original") for part in selective[:-1]] == original


def test_campaign_verifies_deadline_and_override_evidence(tmp_path, monkeypatch):
    import hashlib

    campaign = tmp_path / "campaign"
    runs = tmp_path / "runs"
    manifest = {"repository": "git", "showdown": {"commit": "showdown", "dirty": False},
                "settings": dict(blocks.SETTINGS, resolved_device="cpu")}
    monkeypatch.setattr(blocks, "arm_at", lambda _i: "selective")
    team = "packed-team"
    monkeypatch.setattr(blocks, "TEAM_SHA", hashlib.sha256(team.encode()).hexdigest())
    tag = "battle-" + blocks.FORMAT_ID + "-1"
    trace = {"battle_tag": tag, "turn": 1, "fallback_used": False, "notes": {
        "clock": {"battle_tag": tag, "fallback_reason": "none", "decision_kind": "normal",
                  "budget_s": 10., "elapsed_ms": 1234.},
        "rust_decision": {"mode": "rust-search", "selective_blend_enabled": True,
                          "search_overrode_policy": True, "budget_trimmed": False,
                          "chosen_wire": "move 2", "selective_blend": {
                              "applied": True, "reason": "complete", "shallow_top_action": "move 1"}}}}
    state = {"battle_tag": tag, "format": blocks.FORMAT_ID, "player_username": blocks.ACCOUNT,
             "own_team_sha256": blocks.TEAM_SHA, "own_packed_team": team,
             "open_team_sheets": "reject", "repository": {"commit": manifest["repository"]},
             "showdown": manifest["showdown"],
             "policy_config": {"rust_search_mode": "matrix", "rust_selective_blend": True}}
    record = {"battle_tag": tag, "format": blocks.FORMAT_ID, "open_team_sheets": "reject",
              "policy": "rust-search", "policy_arch": "v5", "v5_arm": "C", "v5_layers": 6,
              "checkpoint_sha256": blocks.CHECKPOINT_SHA, "checkpoint_path": str(runs / blocks.CHECKPOINT),
              "rust_search_settings": dict(manifest["settings"], selective_blend=True),
              "won": True, "lost": False, "fallback_count": 0}
    for field, folder, suffix, payload in (("trace_path", "traces", ".json", [trace]),
                                               ("state_replay_path", "state-replays", ".json", state),
                                               ("replay_path", "replays", ".html", "replay")):
        path = campaign / "selective" / folder / (tag + suffix)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload))
        record[field] = str(path)
    summary = blocks.verify_and_summarize([record], campaign, runs, manifest)["selective"]
    assert summary["policy_overrides"] == summary["blend_shallow_overrides"] == 1
    assert summary["blend_applied"] == 1
    blend = trace["notes"]["rust_decision"]["selective_blend"]
    blend.update(applied=False, reason="deadline")
    trace_path = campaign / "selective" / "traces" / (tag + ".json")
    trace_path.write_text(json.dumps([trace]))
    summary = blocks.verify_and_summarize([record], campaign, runs, manifest)["selective"]
    assert summary["blend_deadline"] == 1
    del trace["notes"]["rust_decision"]["selective_blend"]
    trace_path.write_text(json.dumps([trace]))
    with pytest.raises(ValueError, match="missing selective search audit"):
        blocks.verify_and_summarize([record], campaign, runs, manifest)
