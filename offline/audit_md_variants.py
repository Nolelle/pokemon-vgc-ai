"""Replay saved battles with the experimental reply selector isolated from live play.

Pass --variant a1, a2 or a3, plus the same arguments as audit_ladder_decisions.py. The journal records both
the base audit identity and the experimental implementation to prevent mixed runs.
"""

import argparse
import sys
from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import audit_ladder_decisions as audit
    from . import md_search_variants as selector
else:
    import audit_ladder_decisions as audit
    import md_search_variants as selector


def main():
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--variant", choices=("a1", "a2", "a3"), required=True)
    options, remaining = parser.parse_known_args()
    original_identity = audit.source_identity
    original_search = audit.search.search_public_rust

    def identity():
        return {
            **original_identity(),
            "experiment": {
                "name": options.variant,
                "selector_sha256": audit.checkpoint_sha256(Path(selector.__file__)),
                "runner_sha256": audit.checkpoint_sha256(Path(__file__)),
            },
        }

    def search(battle, team, policy, **kwargs):
        with selector.patch_variant(
            policy,
            kwargs["mirror"],
            actions=kwargs["actions"],
            variant=options.variant,
            seed=kwargs["seed"],
        ):
            return original_search(battle, team, policy, **kwargs)

    with (
        patch.object(sys, "argv", [sys.argv[0], *remaining]),
        patch.object(audit, "source_identity", identity),
        patch.object(audit.search, "search_public_rust", search),
    ):
        return audit.main()


if __name__ == "__main__":
    raise SystemExit(main())
