import hashlib
import json
from pathlib import Path
from types import SimpleNamespace

import pytest

from ladder import run_ladder, v5_blocks


def test_schedule_completes_partial_block_before_advancing():
    a, b, c = v5_blocks.ARMS
    counts = {a.name: 7, b.name: 5, c.name: 5}
    assert v5_blocks.next_block(counts) == (a, 3)
    counts[a.name] = 10
    assert v5_blocks.next_block(counts) == (b, 5)
    counts[b.name] = 10
    assert v5_blocks.next_block(counts) == (c, 5)
    counts = {arm.name: 100 for arm in v5_blocks.ARMS}
    assert v5_blocks.next_block(counts) is None


def test_load_records_refuses_duplicate_and_truncated_log(tmp_path):
    log = tmp_path / "ladder.jsonl"
    line = json.dumps({"battle_tag": "battle-123"}) + "\n"
    log.write_text(line + line)
    with pytest.raises(ValueError, match="duplicate battle"):
        v5_blocks.load_records(log)
    log.write_text(line + '{"battle_tag":')
    with pytest.raises(ValueError, match="incomplete outcome log"):
        v5_blocks.load_records(log)


def test_child_command_keeps_public_gates_and_same_preview_for_v5(tmp_path):
    a, b, c = v5_blocks.ARMS
    for arm in (a, b, c):
        command = v5_blocks.block_command(tmp_path, tmp_path, tmp_path, arm, 3)
        assert "--local-smoke" not in command
        assert "--no-sync-showdown" in command
        assert command[command.index("--n") + 1] == "3"
        assert command[command.index("--max-retries") + 1] == "0"
        assert command[command.index("--policy-mode") + 1] == arm.mode
        assert ("--no-rust-preview-search" in command) == (arm in (b, c))


@pytest.fixture
def campaign(tmp_path, monkeypatch):
    root = tmp_path / "ladder-v5c-ab"
    root.mkdir()
    log = root / "ladder.jsonl"
    team = "packed-team"
    team_hash = hashlib.sha256(team.encode()).hexdigest()
    monkeypatch.setattr(v5_blocks, "TEAM_SHA256", team_hash)
    monkeypatch.setattr(v5_blocks, "verify_inputs", lambda repo, runs: None)
    monkeypatch.setattr(
        run_ladder, "load_credentials", lambda path: SimpleNamespace(username=v5_blocks.ACCOUNT),
    )

    def append(arm, number):
        tag = f"battle-{v5_blocks.FORMAT_ID}-{number}"
        record = {
            "battle_tag": tag,
            "format": v5_blocks.FORMAT_ID,
            "open_team_sheets": "reject",
            "won": True,
            "lost": False,
            "fallback_count": 0,
            "policy": arm.mode,
            "checkpoint_path": str(tmp_path / arm.checkpoint),
            "checkpoint_sha256": arm.sha256,
        }
        for field, directory, suffix in (
            ("trace_path", "traces", ".json"),
            ("state_replay_path", "state-replays", ".json"),
            ("replay_path", "replays", ".html"),
        ):
            path = root / arm.name / directory / (tag + suffix)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text("[]")
            record[field] = str(path)
        Path(record["state_replay_path"]).write_text(json.dumps({
            "battle_tag": tag,
            "format": v5_blocks.FORMAT_ID,
            "player_username": v5_blocks.ACCOUNT,
            "own_team_sha256": team_hash,
            "own_packed_team": team,
            "open_team_sheets": "reject",
            "repository": {"commit": v5_blocks.REPO_COMMIT, "dirty": False},
            "showdown": {"commit": v5_blocks.SHOWDOWN_COMMIT, "dirty": False},
            "policy_config": {"rust_search_mode": "matrix"},
        }))
        with log.open("a") as handle:
            handle.write(json.dumps(record) + "\n")
        return record

    for index, arm in enumerate(v5_blocks.ARMS):
        for offset in range(5):
            append(arm, 5 * index + offset)
    return root, log, append


def test_stop_on_partial_block_and_resume_remainder(campaign, tmp_path, monkeypatch):
    _, log, append = campaign
    first = v5_blocks.ARMS[0]
    requested = []

    def partial_failure(command, **kwargs):
        requested.append(int(command[command.index("--n") + 1]))
        assert len(kwargs["pass_fds"]) == 1
        append(first, 15)
        append(first, 16)
        return SimpleNamespace(returncode=1)

    monkeypatch.setattr(v5_blocks.subprocess, "run", partial_failure)
    with pytest.raises(ValueError, match="2/5 recorded"):
        v5_blocks.run_blocks(tmp_path, tmp_path, dry_run=False, max_blocks=None)
    assert len(v5_blocks.load_records(log)) == 17

    def finish_remaining(command, **kwargs):
        requested.append(int(command[command.index("--n") + 1]))
        for number in (17, 18, 19):
            append(first, number)
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(v5_blocks.subprocess, "run", finish_remaining)
    assert v5_blocks.run_blocks(tmp_path, tmp_path, dry_run=False, max_blocks=1) == 0
    assert requested == [5, 3]
    assert len(v5_blocks.load_records(log)) == 20


def test_dry_run_rejects_unlogged_artifact(campaign, tmp_path):
    root, _, _ = campaign
    (root / v5_blocks.ARMS[0].name / "traces" / "unlogged.json").write_text("[]")
    with pytest.raises(ValueError, match="unlogged or missing traces"):
        v5_blocks.run_blocks(tmp_path, tmp_path, dry_run=True, max_blocks=None)


def test_tie_is_a_completed_record_and_search_fallback_is_detected(campaign, tmp_path):
    root, _, append = campaign
    record = append(v5_blocks.ARMS[0], 15)
    record["won"] = record["lost"] = None
    v5_blocks.verify_record(record, root, tmp_path)
    assert not v5_blocks.used_fallback(record)
    Path(record["trace_path"]).write_text(json.dumps([
        {"notes": {"rust_decision": {"mode": "rust-search-fallback"}}},
    ]))
    assert v5_blocks.used_fallback(record)
