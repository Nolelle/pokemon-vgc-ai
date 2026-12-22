#!/usr/bin/env python
"""Continue the existing three-arm V5 C public ladder comparison in five-game blocks.

The existing ladder outcome log is the source of truth. A partial block can be resumed
after its completed games have been recorded. Use --dry-run to verify the evidence and
show the schedule without connecting to Showdown.
"""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import subprocess
import sys
from dataclasses import dataclass
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FORMAT_ID = "gen9championsvgc2026regmd"
ACCOUNT = "laplacestheorems"
TEAM_SHA256 = "7dc858993f3a3e0457aafc92960cc25569fe8862013610254c60b68ccc9b9c1e"
REPO_COMMIT = "f25097fcf5f97a38390dd495b2d2e58b30a3e6d3"
SHOWDOWN_COMMIT = "71f3f3178ae50583272f9686a29c6c3a877f3e6f"
GAMES_PER_ARM = 100
BLOCK_SIZE = 5


@dataclass(frozen=True)
class Arm:
    name: str
    mode: str
    checkpoint: str
    sha256: str
    preview_search: bool


V5_CHECKPOINT = "v5_extended/12600000/C/policy_1500000.pt"
V5_SHA256 = "4b6f888b998048ab7985c942c93398278c408a2d82702c1bfa8c99656f3ccbd9"
ARMS = (
    Arm(
        "arm_a_v4_search", "rust-search", "rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt",
        "916e401cd5d6e52c333a272dea10ee7f794b3f99cb998a6e0b8b94b5109aa511", True,
    ),
    Arm("arm_b_v5c_policy", "rust", V5_CHECKPOINT, V5_SHA256, False),
    Arm("arm_c_v5c_search", "rust-search", V5_CHECKPOINT, V5_SHA256, False),
)


def verify_inputs(repo: Path, runs: Path) -> None:
    head = subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=repo, text=True)
    if head.strip() != REPO_COMMIT:
        raise ValueError(f"expected campaign repository commit {REPO_COMMIT}, got {head.strip()}")
    changed = subprocess.check_output(
        ["git", "status", "--porcelain", "--", "src", "data", "teams", "ladder/run_ladder.py"],
        cwd=repo, text=True,
    )
    if changed:
        raise ValueError("campaign source, game data, teams, or public ladder runner changed")
    team = (repo / "teams/md_ladder_01.packed.txt").read_text().strip()
    if hashlib.sha256(team.encode()).hexdigest() != TEAM_SHA256:
        raise ValueError("packed ladder team differs from the initial campaign")
    for checkpoint, expected in {arm.checkpoint: arm.sha256 for arm in ARMS}.items():
        with (runs / checkpoint).open("rb") as handle:
            actual = hashlib.file_digest(handle, "sha256").hexdigest()
        if actual != expected:
            raise ValueError(f"checkpoint hash changed: {checkpoint}")


def load_records(log: Path) -> list[dict]:
    raw = log.read_text()
    if not raw.endswith("\n"):
        raise ValueError(f"incomplete outcome log: {log}")
    records = [json.loads(line) for line in raw.splitlines()]
    tags = [record["battle_tag"] for record in records]
    if len(tags) != len(set(tags)):
        raise ValueError("duplicate battle tag in outcome log")
    return records


def arm_for(record: dict) -> Arm:
    for arm in ARMS:
        if (record.get("policy"), record.get("checkpoint_sha256")) == (arm.mode, arm.sha256):
            return arm
    raise ValueError(f"unknown policy/checkpoint for {record.get('battle_tag')}")


def verify_record(record: dict, campaign: Path, runs: Path) -> None:
    arm = arm_for(record)
    tag = record["battle_tag"]
    won, lost = record["won"], record["lost"]
    valid_result = (won is None and lost is None) or (
        isinstance(won, bool) and isinstance(lost, bool) and won != lost
    )
    if (
        not tag.startswith(f"battle-{FORMAT_ID}-")
        or record.get("format") != FORMAT_ID
        or record.get("open_team_sheets") != "reject"
        or not valid_result
        or type(record.get("fallback_count")) is not int
        or record["fallback_count"] < 0
        or Path(record["checkpoint_path"]).resolve() != (runs / arm.checkpoint).resolve()
    ):
        raise ValueError(f"invalid campaign outcome: {tag}")
    artifacts = campaign / arm.name
    for field, directory, suffix in (
        ("trace_path", "traces", ".json"),
        ("state_replay_path", "state-replays", ".json"),
        ("replay_path", "replays", ".html"),
    ):
        path = Path(record[field])
        if (
            path.parent.resolve() != (artifacts / directory).resolve()
            or not path.name.endswith(tag + suffix)
            or not path.is_file()
        ):
            raise ValueError(f"missing or misplaced {field} for {tag}")
    state = json.loads(Path(record["state_replay_path"]).read_text())
    if (
        state.get("battle_tag") != tag
        or state.get("format") != FORMAT_ID
        or state.get("player_username") != ACCOUNT
        or state.get("own_team_sha256") != TEAM_SHA256
        or hashlib.sha256(state["own_packed_team"].encode()).hexdigest() != TEAM_SHA256
        or state.get("open_team_sheets") != "reject"
        or state.get("repository", {}).get("commit") != REPO_COMMIT
        or state.get("showdown") != {"commit": SHOWDOWN_COMMIT, "dirty": False}
        or state.get("policy_config", {}).get("rust_search_mode") != "matrix"
    ):
        raise ValueError(f"state replay differs from the campaign contract: {tag}")


def verify_artifacts(records: list[dict], campaign: Path) -> None:
    """Do not silently continue past completed but unlogged artifacts after a crash."""
    for field, directory, pattern in (
        ("trace_path", "traces", "*.json"),
        ("state_replay_path", "state-replays", "*.json"),
        ("replay_path", "replays", "*.html"),
    ):
        expected = {Path(record[field]).resolve() for record in records}
        actual = {
            path.resolve()
            for arm in ARMS
            for path in (campaign / arm.name / directory).glob(pattern)
        }
        if expected != actual:
            raise ValueError(f"unlogged or missing {directory} artifacts; reconcile outcome log")


def used_fallback(record: dict) -> bool:
    if record["fallback_count"]:
        return True
    traces = json.loads(Path(record["trace_path"]).read_text())
    return any(
        trace.get("notes", {}).get("rust_decision", {}).get("mode") == "rust-search-fallback"
        for trace in traces
    )


def counts_for(records: list[dict]) -> dict[str, int]:
    counts = {arm.name: 0 for arm in ARMS}
    for record in records:
        counts[arm_for(record).name] += 1
    if any(count > GAMES_PER_ARM for count in counts.values()):
        raise ValueError("campaign already exceeds the per-arm target")
    return counts


def next_block(counts: dict[str, int]) -> tuple[Arm, int] | None:
    """Fill each arm to the next five-game boundary, preserving ABC block order."""
    for boundary in range(BLOCK_SIZE, GAMES_PER_ARM + 1, BLOCK_SIZE):
        for arm in ARMS:
            remaining = boundary - counts[arm.name]
            if remaining > 0:
                return arm, remaining
    return None


def block_command(
    repo: Path, runs: Path, campaign: Path, arm: Arm, n_games: int,
) -> list[str]:
    command = [
        str(repo / ".venv/bin/python"), "-u", str(repo / "ladder/run_ladder.py"),
        "--no-sync-showdown", "--n", str(n_games), "--max-retries", "0",
        "--team", str(repo / "teams/md_ladder_01.packed.txt"),
        "--credentials-file", str(REPO / ".showdown-credentials.json"),
        "--policy-mode", arm.mode, "--policy-checkpoint", str(runs / arm.checkpoint),
        "--artifacts-dir", str(campaign / arm.name), "--log", str(campaign / "ladder.jsonl"),
        "--device", "auto", "--rust-search-mode", "matrix", "--replica-seed", "1",
        "--rust-turn2-branch", "1", "--rust-mcts-simulations", "96",
    ]
    if arm.mode == "rust-search":
        command += [
            "--replica-worlds", "10", "--replica-actions", "8", "--replica-seeds", "4",
            "--replica-iterations", "2000",
        ]
    if not arm.preview_search:
        command.append("--no-rust-preview-search")
    return command


def describe(counts: dict[str, int]) -> None:
    print(", ".join(f"{arm.name}: {counts[arm.name]}/{GAMES_PER_ARM}" for arm in ARMS), flush=True)


def run_blocks(repo: Path, runs: Path, *, dry_run: bool, max_blocks: int | None) -> int:
    campaign = runs / "ladder-v5c-ab"
    log = campaign / "ladder.jsonl"
    verify_inputs(repo, runs)
    records = load_records(log)
    for record in records:
        verify_record(record, campaign, runs)
    verify_artifacts(records, campaign)
    counts = counts_for(records)
    describe(counts)
    block = next_block(counts)
    if block is None or dry_run:
        if block is not None:
            arm, n_games = block
            print(f"Next: {arm.name}, {n_games} games; {3 * GAMES_PER_ARM - len(records)} remaining")
            print("Command:", *block_command(repo, runs, campaign, arm, n_games))
        return 0

    # Use the runner's credential loader without printing the credential object. The
    # same account is essential for the single-rating comparison.
    sys.path.insert(0, str(REPO))
    from ladder.run_ladder import load_credentials

    if load_credentials(REPO / ".showdown-credentials.json").username.lower() != ACCOUNT:
        raise ValueError("configured Showdown account does not match the campaign")
    environment = os.environ.copy()
    environment["PYTHONPATH"] = str(repo / "src")
    completed_blocks = 0
    # The child inherits the lock so an interrupted wrapper cannot start a second
    # session while the first child is still playing. Leave the lock file in place.
    with (campaign / "blocks.lock").open("a") as lock:
        try:
            fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError as exc:
            raise ValueError("another campaign block process holds the lock") from exc
        if load_records(log) != records:
            raise ValueError("campaign changed while acquiring lock; rerun to resume")
        while block is not None and (max_blocks is None or completed_blocks < max_blocks):
            arm, n_games = block
            verify_inputs(repo, runs)
            print(f"Starting {arm.name}: {n_games} games", flush=True)
            result = subprocess.run(
                block_command(repo, runs, campaign, arm, n_games), cwd=repo,
                env=environment, pass_fds=(lock.fileno(),), check=False,
            )
            updated = load_records(log)
            if updated[:len(records)] != records:
                raise ValueError("previous outcome records changed during block")
            added = updated[len(records):]
            for record in added:
                verify_record(record, campaign, runs)
                if arm_for(record) != arm:
                    raise ValueError("unexpected arm appended during block")
            verify_artifacts(updated, campaign)
            counts = counts_for(updated)
            describe(counts)
            if result.returncode != 0 or len(added) != n_games:
                raise ValueError(
                    f"block stopped with exit {result.returncode}: {len(added)}/{n_games} recorded"
                )
            if any(used_fallback(record) for record in added):
                raise ValueError("block used fallback decisions; review the traces before resuming")
            records = updated
            completed_blocks += 1
            block = next_block(counts)
    return 0


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-blocks", type=int, help="stop after this many completed blocks")
    args = parser.parse_args()
    if args.max_blocks is not None and args.max_blocks < 1:
        parser.error("--max-blocks must be positive")
    try:
        return run_blocks(
            args.repo.resolve(), args.runs_dir.resolve(),
            dry_run=args.dry_run, max_blocks=args.max_blocks,
        )
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Campaign stopped: {exc}", file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
