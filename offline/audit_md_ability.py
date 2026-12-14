"""Run the unassigned-ability candidate on the original 591 public decisions."""

from pathlib import Path
from unittest.mock import patch

from offline import arena_md_ability as candidate
from offline import audit_ladder_decisions as audit
from vgc.rl import ability_fallback


def main():
    original_identity = audit.source_identity

    def identity():
        return {
            **original_identity(),
            "experiment": {
                "name": "ability",
                "fallback_sha256": audit.checkpoint_sha256(Path(ability_fallback.__file__)),
                "selector_sha256": audit.checkpoint_sha256(Path(candidate.__file__)),
                "runner_sha256": audit.checkpoint_sha256(Path(__file__)),
            },
        }

    with (
        patch.object(audit, "source_identity", identity),
        patch.object(audit.search, "_opponent_sets", candidate.fill_abilities),
    ):
        return audit.main()


if __name__ == "__main__":
    raise SystemExit(main())
