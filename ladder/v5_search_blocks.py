#!/usr/bin/env python
"""Run a paired, resumable 200-game A/B of original V5 C matrix search vs selective blend."""

from __future__ import annotations

import argparse
import fcntl
import hashlib
import json
import os
import statistics
import subprocess
import sys
from collections import Counter
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
FORMAT_ID = "gen9championsvgc2026regmd"
ACCOUNT = "laplacestheorems"
TEAM = "teams/md_ladder_01.packed.txt"
TEAM_SHA = "7dc858993f3a3e0457aafc92960cc25569fe8862013610254c60b68ccc9b9c1e"
CHECKPOINT = "v5_extended/12600000/C/policy_1500000.pt"
CHECKPOINT_SHA = "4b6f888b998048ab7985c942c93398278c408a2d82702c1bfa8c99656f3ccbd9"
ARMS = ("original", "selective")
BLOCK_SIZE = 5
GAMES_PER_ARM = 100
SCHEDULE = (ARMS[0], ARMS[1], ARMS[1], ARMS[0]) * (GAMES_PER_ARM // (2 * BLOCK_SIZE))
SETTINGS = {
    "policy_mode": "rust-search", "mode": "matrix", "worlds": 10,
    "actions": 8, "seeds": 4, "iterations": 2000, "seed": 1,
    "preview_search": False, "turn2_branch": 1, "mcts_simulations": 96,
    "device": "auto",
}


def sha(path: Path) -> str:
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def git(repo: Path, *args: str) -> str:
    return subprocess.check_output(["git", *args], cwd=repo, text=True).strip()


def identity(repo: Path, runs: Path) -> dict:
    if hashlib.sha256((repo / TEAM).read_text().strip().encode()).hexdigest() != TEAM_SHA:
        raise ValueError("team differs from the original V5 C ladder campaign")
    if sha(runs / CHECKPOINT) != CHECKPOINT_SHA:
        raise ValueError("original V5 C checkpoint digest mismatch")
    paths = {repo / path for path in (TEAM, "ladder/run_ladder.py", "ladder/v5_search_blocks.py")}
    for relative in ("src", "data/champions", "data/usage"):
        paths.update(path for path in (repo / relative).rglob("*")
                     if path.is_file() and "__pycache__" not in path.parts
                     and path.suffix != ".pyc" and path.name != ".DS_Store")
    source_digest = hashlib.sha256()
    for path in sorted(paths):
        source_digest.update(str(path.relative_to(repo)).encode() + b"\0" + sha(path).encode())
    sys.path.insert(0, str(repo / "src"))
    from vgc.config import SHOWDOWN_REPO
    import torch

    showdown = {"commit": git(SHOWDOWN_REPO, "rev-parse", "HEAD"),
                "dirty": bool(git(SHOWDOWN_REPO, "status", "--porcelain"))}
    if showdown["dirty"]:
        raise ValueError("Showdown checkout is dirty")
    return {"repository": git(repo, "rev-parse", "HEAD"), "showdown": showdown,
            "source_digest": source_digest.hexdigest(), "checkpoint": CHECKPOINT_SHA,
            "team": TEAM_SHA, "account": ACCOUNT,
            "settings": dict(SETTINGS, resolved_device="mps" if torch.backends.mps.is_available() else "cpu"),
            "block_size": BLOCK_SIZE, "schedule": list(SCHEDULE)}


def read_log(path: Path) -> list[dict]:
    if not path.exists():
        return []
    raw = path.read_text()
    if raw and not raw.endswith("\n"):
        raise ValueError("incomplete outcome log")
    return [json.loads(line) for line in raw.splitlines()]


def arm_at(index: int) -> str:
    return SCHEDULE[index // BLOCK_SIZE]


def next_block(count: int) -> tuple[str, int] | None:
    if count >= len(SCHEDULE) * BLOCK_SIZE:
        return None
    return arm_at(count), BLOCK_SIZE - count % BLOCK_SIZE


def verify_and_summarize(records: list[dict], campaign: Path, runs: Path, manifest: dict) -> dict:
    tags = set()
    artifacts = {"trace_path": ("traces", "*.json"),
                 "state_replay_path": ("state-replays", "*.json"),
                 "replay_path": ("replays", "*.html")}
    expected_paths = {field: set() for field in artifacts}
    counts = {arm: Counter() for arm in ARMS}
    elapsed = {arm: [] for arm in ARMS}
    if len(records) > len(SCHEDULE) * BLOCK_SIZE:
        raise ValueError("too many completed games")
    for i, record in enumerate(records):
        arm = arm_at(i)
        active = arm == "selective"
        tag = record["battle_tag"]
        settings = dict(manifest["settings"], selective_blend=active)
        if (tag in tags or not tag.startswith(f"battle-{FORMAT_ID}-")
                or record["format"] != FORMAT_ID or record["open_team_sheets"] != "reject"
                or record["policy"] != "rust-search" or record.get("policy_arch") != "v5"
                or record.get("v5_arm") != "C" or record.get("v5_layers") != 6
                or record["checkpoint_sha256"] != CHECKPOINT_SHA
                or Path(record["checkpoint_path"]).resolve() != (runs / CHECKPOINT).resolve()
                or record.get("rust_search_settings") != settings):
            raise ValueError(f"wrong or duplicate campaign record: {tag}")
        tags.add(tag)
        for field, (folder, pattern) in artifacts.items():
            path = Path(record[field]).resolve()
            if (path.parent != (campaign / arm / folder).resolve() or not path.is_file()
                    or not path.name.endswith(tag + pattern[1:])):
                raise ValueError(f"invalid {field} for {tag}")
            expected_paths[field].add(path)
        state = json.loads(Path(record["state_replay_path"]).read_text())
        config = state["policy_config"]
        if (state["battle_tag"] != tag or state["format"] != FORMAT_ID
                or state["player_username"].lower() != ACCOUNT
                or state["own_team_sha256"] != TEAM_SHA
                or hashlib.sha256(state["own_packed_team"].encode()).hexdigest() != TEAM_SHA
                or state["open_team_sheets"] != "reject"
                or state["repository"]["commit"] != manifest["repository"]
                or state["showdown"] != manifest["showdown"]
                or config["rust_search_mode"] != "matrix"
                or config["rust_selective_blend"] is not active):
            raise ValueError(f"state replay contract mismatch: {tag}")
        c = counts[arm]
        won, lost = record["won"], record["lost"]
        if (won, lost) not in ((True, False), (False, True), (None, None)):
            raise ValueError(f"invalid result: {tag}")
        c["games"] += 1
        c["wins" if won else "losses" if lost else "ties"] += 1
        traces = json.loads(Path(record["trace_path"]).read_text())
        if not traces or sum(bool(trace["fallback_used"]) for trace in traces) != record["fallback_count"]:
            raise ValueError(f"missing traces or inconsistent fallback count: {tag}")
        for trace in traces:
            notes = trace["notes"]
            clock = notes.get("clock")
            if trace["battle_tag"] != tag or (clock and clock["battle_tag"] != tag):
                raise ValueError(f"trace battle mismatch: {tag}")
            if trace["turn"] == 0 or (clock and clock["decision_kind"] == "preview"):
                c["preview_fallbacks"] += bool(trace["fallback_used"])
                continue
            c["decisions"] += 1
            if not clock and trace["fallback_used"]:
                c["fallbacks"] += 1
                c["clock_missing_on_fallback"] += 1
                continue
            if not clock:
                raise ValueError(f"missing clock evidence: {tag}")
            elapsed[arm].append(clock["elapsed_ms"])
            c["clock_" + clock["fallback_reason"]] += 1
            c["clock_unknown_budget"] += clock["budget_s"] is None
            c["fallbacks"] += bool(trace["fallback_used"])
            note = notes.get("rust_decision")
            if not note and trace["fallback_used"]:
                continue
            if not note or note.get("selective_blend_enabled") is not active:
                raise ValueError(f"missing search evidence: {tag}")
            c["rust_fallbacks"] += note["mode"] == "rust-search-fallback"
            c["budget_trimmed"] += bool(note.get("budget_trimmed"))
            if isinstance(note.get("search_overrode_policy"), bool):
                c["policy_override_known"] += 1
                c["policy_overrides"] += note["search_overrode_policy"]
            if active:
                blend = note.get("selective_blend")
                if not isinstance(blend, dict) or not isinstance(blend.get("applied"), bool):
                    raise ValueError(f"missing selective search audit: {tag}")
                c["blend_" + blend["reason"]] += 1
                c["blend_applied"] += blend["applied"]
                if blend.get("shallow_top_action") is not None and blend["applied"]:
                    c["blend_shallow_comparisons"] += 1
                    c["blend_shallow_overrides"] += note["chosen_wire"] != blend["shallow_top_action"]
    for field, (folder, pattern) in artifacts.items():
        actual = {p.resolve() for arm in ARMS for p in (campaign / arm / folder).glob(pattern)}
        if actual != expected_paths[field]:
            raise ValueError(f"unlogged or missing {folder} artifacts; reconcile before resuming")
    summary = {}
    for arm in ARMS:
        summary[arm] = dict(counts[arm])
        values = elapsed[arm]
        if values:
            summary[arm]["median_ms"] = statistics.median(values)
            summary[arm]["p95_ms"] = sorted(values)[int((len(values) - 1) * .95)]
            summary[arm]["max_ms"] = max(values)
    return summary


def command(repo: Path, runs: Path, campaign: Path, arm: str, games: int) -> list[str]:
    args = [str(repo / ".venv/bin/python"), "-u", str(repo / "ladder/run_ladder.py"),
            "--n", str(games), "--max-retries", "0", "--no-sync-showdown",
            "--team", str(repo / TEAM), "--policy-mode", "rust-search",
            "--policy-checkpoint", str(runs / CHECKPOINT), "--device", "auto",
            "--no-rust-preview-search", "--rust-search-mode", "matrix",
            "--replica-worlds", "10", "--replica-actions", "8", "--replica-seeds", "4",
            "--replica-iterations", "2000", "--replica-seed", "1", "--rust-turn2-branch", "1",
            "--artifacts-dir", str(campaign / arm), "--log", str(campaign / "ladder.jsonl")]
    if arm == "selective":
        args.append("--rust-selective-blend")
    return args


def write_json(path: Path, data: dict) -> None:
    temporary = path.with_suffix(".tmp")
    temporary.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    temporary.replace(path)


def run(repo: Path, runs: Path, campaign: Path, dry: bool, max_blocks: int | None) -> None:
    manifest = identity(repo, runs)
    manifest_path = campaign / "manifest.json"
    log = campaign / "ladder.jsonl"

    def read_verified() -> tuple[list[dict], dict]:
        records = read_log(log)
        if manifest_path.exists():
            if json.loads(manifest_path.read_text()) != manifest:
                raise ValueError("campaign inputs changed since the first block")
        elif records:
            raise ValueError("missing campaign manifest")
        return records, verify_and_summarize(records, campaign, runs, manifest)

    if dry:
        records, summary = read_verified()
        print(json.dumps(summary, indent=2))
        block = next_block(len(records))
        if block:
            print("Next:", *command(repo, runs, campaign, *block))
        return
    campaign.mkdir(parents=True, exist_ok=True)
    with (campaign / "blocks.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        records, summary = read_verified()
        if not manifest_path.exists():
            write_json(manifest_path, manifest)
        sys.path.insert(0, str(repo))
        from ladder.run_ladder import load_credentials

        if load_credentials(repo / ".showdown-credentials.json").username.lower() != ACCOUNT:
            raise ValueError("configured ladder account differs from the original campaign")
        completed_blocks = 0
        env = os.environ.copy()
        env["PYTHONPATH"] = str(repo / "src")
        while (block := next_block(len(records))) and (max_blocks is None or completed_blocks < max_blocks):
            if identity(repo, runs) != manifest:
                raise ValueError("campaign input changed during execution")
            arm, n = block
            print(f"Starting {arm}: {n} games", flush=True)
            result = subprocess.run(command(repo, runs, campaign, arm, n), cwd=repo,
                                    env=env, pass_fds=(lock.fileno(),), check=False)
            updated, summary = read_verified()
            if updated[:len(records)] != records:
                raise ValueError("previous log records changed")
            write_json(campaign / "summary.json", summary)
            print(json.dumps(summary), flush=True)
            if result.returncode or len(updated) - len(records) != n:
                raise ValueError(f"block incomplete (exit {result.returncode}); rerun to resume")
            records = updated
            completed_blocks += 1


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--repo", type=Path, default=REPO)
    parser.add_argument("--runs-dir", type=Path, default=REPO / "runs")
    parser.add_argument("--campaign", type=Path, help="defaults to <runs-dir>/ladder-v5-search-ab")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--max-blocks", type=int)
    args = parser.parse_args()
    if args.max_blocks is not None and args.max_blocks < 1:
        parser.error("--max-blocks must be positive")
    runs = args.runs_dir.resolve()
    try:
        run(args.repo.resolve(), runs, (args.campaign or runs / "ladder-v5-search-ab").resolve(),
            args.dry_run, args.max_blocks)
    except (OSError, ValueError, KeyError, subprocess.CalledProcessError) as exc:
        print(f"Campaign stopped: {exc}", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
