"""Run the existing selective deep search on saved decisions without changing live play."""

from dataclasses import asdict
from pathlib import Path
from unittest.mock import patch

from vgc.rl.rust_mcts import HybridConfig

if __package__:
    from . import audit_ladder_decisions as audit
else:
    import audit_ladder_decisions as audit


def main():
    config = HybridConfig()
    original_identity = audit.source_identity
    original_search = audit.search.search_public_rust
    analyze = audit.analyze_decision
    refinement = {}

    def identity():
        return {
            **original_identity(),
            "experiment": {
                "name": "hybrid",
                "config": asdict(config),
                "runner_sha256": audit.checkpoint_sha256(Path(__file__)),
            },
        }

    def search(*args, **kwargs):
        result, info = original_search(*args, **kwargs, hybrid_mcts=config)
        refinement.update(info["hybrid"])
        return result, info

    def capture(*args, **kwargs):
        refinement.clear()
        row = analyze(*args, **kwargs)
        return {**row, "refinement": dict(refinement)}

    with (
        patch.object(audit, "source_identity", identity),
        patch.object(audit.search, "search_public_rust", search),
        patch.object(audit, "analyze_decision", capture),
    ):
        return audit.main()


if __name__ == "__main__":
    raise SystemExit(main())
