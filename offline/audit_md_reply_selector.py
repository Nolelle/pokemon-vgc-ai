"""Replay saved battles with the experimental reply selector isolated from live play.

Accepts the same arguments as audit_ladder_decisions.py. The journal records both
the base audit identity and the experimental implementation to prevent mixed runs.
"""

from pathlib import Path
from unittest.mock import patch

if __package__:
    from . import audit_ladder_decisions as audit
    from . import md_reply_selector as selector
else:
    import audit_ladder_decisions as audit
    import md_reply_selector as selector


def main():
    original_identity = audit.source_identity
    original_search = audit.search.search_public_rust

    def identity():
        return {
            **original_identity(),
            "experiment": {
                "name": "distinct_opponent_moves",
                "selector_sha256": audit.checkpoint_sha256(Path(selector.__file__)),
                "runner_sha256": audit.checkpoint_sha256(Path(__file__)),
            },
        }

    def search(battle, team, policy, **kwargs):
        with selector.patch_opponent_reply_selector(
            policy, kwargs["mirror"], actions=kwargs["actions"]
        ):
            return original_search(battle, team, policy, **kwargs)

    with (
        patch.object(audit, "source_identity", identity),
        patch.object(audit.search, "search_public_rust", search),
    ):
        return audit.main()


if __name__ == "__main__":
    raise SystemExit(main())
