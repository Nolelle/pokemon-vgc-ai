"""Evaluate one extra continuation turn before the first public faint. Offline only."""

from functools import partial
from pathlib import Path
from unittest.mock import patch

from offline import arena_md_search as arena
from offline import arena_md_width as width
from offline import audit_ladder_decisions as audit
from vgc.rl.rust_search import search_public_rust


def opening_search(battle, team, policy, **kwargs):
    memory = kwargs["memory"]
    opening = all(memory.faint_count(role) == 0 for role in ("p1", "p2"))
    depth = 2 if opening else 1
    result, info = search_public_rust(battle, team, policy, rollout_turns=depth, **kwargs)
    return result, {**info, "wide": {"rollout_turns": depth}}


def main():
    identity = audit.source_identity

    def source():
        return {
            **identity(),
            "opening_sha256": arena.waves.digest(Path(__file__)),
            "route_sha256": arena.waves.digest(Path(width.__file__)),
        }

    def play(*args, **kwargs):
        record = routed(*args, **kwargs)
        record["depth_decisions"] = [
            dict(turn=d["turn"], elapsed_s=d["elapsed_s"], **d["wide"])
            for d in record.pop("wide_decisions")
        ]
        return record

    routed = partial(
        width.play_width_leg, play_leg=arena.play_leg, search_wide=opening_search, settings={}
    )
    with (
        patch.object(arena, "VARIANTS", ("opening",)),
        patch.object(arena, "play_leg", play),
        patch.object(audit, "source_identity", source),
    ):
        arena.main()


if __name__ == "__main__":
    main()
