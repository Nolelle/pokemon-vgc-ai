from collections import Counter
from itertools import permutations
import hashlib
import json

import pytest

from ladder import v5_ablation_blocks as blocks


def test_schedule_counters_balanced_every_permutation_round_and_resumes():
    assert len(blocks.SCHEDULE) * blocks.BLOCK_SIZE == 270
    assert blocks.SCHEDULE == blocks.make_schedule()
    assert Counter(blocks.SCHEDULE) == {arm: 18 for arm in blocks.ARMS}
    triplets = [blocks.SCHEDULE[i:i + 3] for i in range(0, 54, 3)]
    for start in range(0, len(triplets), 6):
        assert set(triplets[start:start + 6]) == set(permutations(blocks.ARMS))
    for i in range(270):
        assert blocks.next_block(i) == (blocks.SCHEDULE[i // 5], 5 - i % 5)
    assert blocks.next_block(270) is None


def test_commands_differ_only_in_ablation_and_artifacts_and_isolate_smoke(tmp_path):
    commands = {arm: blocks.command(tmp_path, tmp_path, tmp_path, arm, 5)
                for arm in blocks.ARMS}
    reference = commands["original"]
    for arm, cmd in commands.items():
        assert cmd[-2:] == ["--rust-ablation", arm]
        assert "--rust-selective-blend" not in cmd
        normalized = list(cmd)
        normalized[-1] = "original"
        normalized[cmd.index("--artifacts-dir") + 1] = str(tmp_path / "original")
        assert normalized == reference
    smoke = blocks.command(tmp_path, tmp_path, tmp_path, "depth", 1, local_smoke=True)
    assert "--local-smoke" in smoke
    assert smoke[smoke.index("--log") + 1] == str(tmp_path / "local-smoke/ladder.jsonl")
    assert smoke[smoke.index("--artifacts-dir") + 1] == str(tmp_path / "local-smoke/depth")


@pytest.mark.parametrize("arm, cutoff", [("original", .01), ("width", 0.0), ("depth", .01)])
def test_evidence_requires_correct_single_ablation(tmp_path, monkeypatch, arm, cutoff):
    campaign = tmp_path / "campaign"
    runs = tmp_path / "runs"
    manifest = {"repository": "git", "showdown": {"commit": "showdown", "dirty": False},
                "settings": dict(blocks.SETTINGS, resolved_device="cpu")}
    monkeypatch.setattr(blocks, "arm_at", lambda _i: arm)
    team = "packed-team"
    monkeypatch.setattr(blocks, "TEAM_SHA", hashlib.sha256(team.encode()).hexdigest())
    tag = "battle-" + blocks.FORMAT_ID + "-1"
    active = arm == "depth"
    rust = {"mode": "rust-search", "selective_blend_enabled": active,
            "ablation": arm, "own_prior_cutoff": cutoff, "search_overrode_policy": True,
            "budget_trimmed": False, "chosen_wire": "move 2"}
    if active:
        rust["selective_blend"] = {
            "applied": True, "reason": "complete", "shallow_top_action": "move 1"}
    trace = {"battle_tag": tag, "turn": 1, "fallback_used": False, "notes": {
        "clock": {"battle_tag": tag, "fallback_reason": "none", "decision_kind": "normal",
                  "budget_s": 10., "elapsed_ms": 1234.},
        "rust_decision": rust}}
    state = {"battle_tag": tag, "format": blocks.FORMAT_ID, "player_username": blocks.ACCOUNT,
             "own_team_sha256": blocks.TEAM_SHA, "own_packed_team": team,
             "open_team_sheets": "reject", "repository": {"commit": manifest["repository"]},
             "showdown": manifest["showdown"], "policy_config": {
                 "rust_search_mode": "matrix", "rust_selective_blend": active,
                 "rust_search_ablation": arm}}
    record = {"battle_tag": tag, "format": blocks.FORMAT_ID, "open_team_sheets": "reject",
              "policy": "rust-search", "policy_arch": "v5", "v5_arm": "C", "v5_layers": 6,
              "checkpoint_sha256": blocks.CHECKPOINT_SHA, "checkpoint_path": str(runs / blocks.CHECKPOINT),
              "rust_search_settings": dict(manifest["settings"], selective_blend=active, ablation=arm),
              "won": True, "lost": False, "fallback_count": 0}
    for field, folder, suffix, payload in (
        ("trace_path", "traces", ".json", [trace]),
        ("state_replay_path", "state-replays", ".json", state),
        ("replay_path", "replays", ".html", "replay"),
    ):
        path = campaign / arm / folder / (tag + suffix)
        path.parent.mkdir(parents=True)
        path.write_text(json.dumps(payload))
        record[field] = str(path)
    summary = blocks.verify_and_summarize([record], campaign, runs, manifest)[arm]
    assert summary["games"] == summary["policy_overrides"] == 1
    if active:
        assert summary["blend_applied"] == summary["blend_shallow_overrides"] == 1
    trace_path = campaign / arm / "traces" / (tag + ".json")
    rust["own_prior_cutoff"] = .01 if arm == "width" else 0.0
    trace_path.write_text(json.dumps([trace]))
    with pytest.raises(ValueError, match="missing search evidence"):
        blocks.verify_and_summarize([record], campaign, runs, manifest)
    rust["own_prior_cutoff"] = cutoff
    if active:
        rust["selective_blend"].update(applied=False, reason="deadline")
        trace_path.write_text(json.dumps([trace]))
        result = blocks.verify_and_summarize([record], campaign, runs, manifest)[arm]
        assert result["blend_deadline"] == 1
    else:
        rust["selective_blend"] = {"applied": True, "reason": "complete"}
        trace_path.write_text(json.dumps([trace]))
        with pytest.raises(ValueError, match="unexpected depth audit"):
            blocks.verify_and_summarize([record], campaign, runs, manifest)
