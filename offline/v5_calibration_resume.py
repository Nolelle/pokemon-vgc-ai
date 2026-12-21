"""Resume the fixed experiment from its separately pinned Showdown checkout."""

import fcntl
import os
import json
from pathlib import Path
import sys

from ladder import v5_calibration_blocks as blocks

runner = blocks.runner


def main():
    repo = runner.REPO
    base = Path(__file__).resolve().parents[1]
    if repo != base / "runs/v5_calibration/synced" or Path.cwd() != repo:
        raise ValueError("Use the isolated refreshed checkout")
    first = base / "runs/ladder-v5-calibration"
    with (first / "blocks.lock").open("a") as lock, blocks.campaign():
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = json.loads((first / "manifest.json").read_text())
        records = runner.previous.read_log(first / "ladder.jsonl")
        if len(records) != 270 or len(records) % runner.BLOCK_SIZE:
            raise ValueError("Unexpected prefix")
        blocks.verify(records, first, base / "runs", manifest)
        new = runner.identity(repo, repo / "runs")
        for key in manifest:
            if key not in ("repository", "source_digest", "showdown") and manifest[key] != new[key]:
                raise ValueError(f"Changed {key}")
        for folder in ("src", "ladder", "data/usage", "data/champions"):

            def files(root):
                return {
                    p.relative_to(root)
                    for p in (root / folder).rglob("*")
                    if p.is_file() and "__pycache__" not in p.parts and p.name != ".DS_Store"
                }

            if files(base) != files(repo):
                raise ValueError(f"File list changed in {folder}")
            for rel in files(base):
                a, b = base / rel, repo / rel
                if a.read_bytes() == b.read_bytes():
                    continue
                if str(rel) not in (
                    "data/champions/mechanics_catalog.json",
                    "data/champions/mechanics_coverage.json",
                ):
                    raise ValueError(f"Input changed {rel}")
                left, right = json.loads(a.read_text()), json.loads(b.read_text())
                for value in (left, right):
                    if rel.name == "mechanics_catalog.json":
                        for k in ("showdown_repo", "showdown_commit"):
                            value["generated_from"].pop(k)
                    else:
                        value.pop("catalog_sha256")
                if left != right:
                    raise ValueError(f"Game data changed {rel}")
        runner.SCHEDULE = runner.SCHEDULE[len(records) // runner.BLOCK_SIZE :]
        if "--dry-run" not in sys.argv:
            from ladder.run_ladder import load_credentials, USERNAME_ENV, PASSWORD_ENV

            account = load_credentials(base / ".showdown-credentials.json")
            os.environ[USERNAME_ENV] = account.username
            os.environ[PASSWORD_ENV] = account.password
        runner.run(repo, repo / "runs", blocks.ROOT, "--dry-run" in sys.argv, None)


if __name__ == "__main__":
    main()
