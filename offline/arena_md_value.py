"""Ablate only the nonterminal leaf evaluator in turn search, keeping preview fixed."""

from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch
from torch.nn import functional as F

from offline import arena_md_search as arena
from offline import audit_ladder_decisions as audit
from vgc.rl import history_adapter, public_history

MODEL = Path("runs/roadmap_dec12/v5_128/control.pt")


@torch.no_grad()
def calibrated_values(policy, adapter, obs):
    """The masked control's input after context is identically zero."""
    if adapter.history:
        raise ValueError("Direct search cannot supply the simulated event history")
    x = torch.from_numpy(np.ascontiguousarray(obs, dtype=np.float32)).to(policy.device)
    context = policy.encode_board(x).context
    projection, activation, out = adapter.delta
    update = out(
        activation(F.linear(context, projection.weight[:, : policy.width], projection.bias))
    )
    values = policy.value_from_context(context + update)[0]
    return values.cpu().numpy()


def main():
    schema = arena.waves.digest(Path(public_history.__file__))
    adapter = history_adapter.HistoryAdapter.load(
        MODEL, arena.waves.digest(arena.waves.CHAMP), schema
    )
    original_identity = audit.source_identity
    original_play = arena.play_leg

    def source():
        return {
            **original_identity(),
            "leaf_control": {
                "model": arena.waves.digest(MODEL),
                "schema": schema,
                "adapter": arena.waves.digest(Path(history_adapter.__file__)),
                "runner": arena.waves.digest(Path(__file__)),
            },
        }

    def play(worker, space, teams, ladder, policies, job, leg, mode, variant, _rule):
        count = 0

        def rule(policy, *args, **kwargs):
            adapter.to(policy.device)

            def evaluate(obs):
                nonlocal count
                count += len(obs)
                return calibrated_values(policy, adapter, obs)

            return patch.object(policy, "values_from_obs", evaluate)

        row = original_play(worker, space, teams, ladder, policies, job, leg, mode, variant, rule)
        if bool(row["candidate"]) != bool(count):
            raise RuntimeError("Unexpected candidate routing")
        return {**row, "calibrated_leaves": count}

    with (
        patch.object(arena, "VARIANTS", ("value",)),
        patch.object(arena, "play_leg", play),
        patch.object(audit, "source_identity", source),
    ):
        arena.main()


if __name__ == "__main__":
    main()
