"""Offline v5 policy adapter. Never accept privileged direct-state observations."""

from __future__ import annotations

from dataclasses import replace
from pathlib import Path

import torch
from torch import nn

from vgc.rl.public_history import HISTORY_MON_WIDTH, HISTORY_OBS_SIZE, V5_OBS_SIZE

BASE_SIZE = V5_OBS_SIZE - HISTORY_OBS_SIZE


class HistoryAdapter(nn.Module):
    """Residual correction shared by the value and two action heads of a frozen v4."""

    def __init__(self, width: int, *, history: bool, hidden: int = 128):
        super().__init__()
        self.history = history
        self.hidden = hidden
        self.width = width
        self.move = nn.Linear(width, 16, bias=False)
        self.delta = nn.Sequential(
            nn.Linear(width + 4 * (32 + HISTORY_MON_WIDTH - 2) + 1, hidden),
            nn.SiLU(),
            nn.Linear(hidden, width, bias=False),
        )
        nn.init.zeros_(self.delta[-1].weight)

    def forward(self, base, enc, obs):
        if obs.ndim != 2 or obs.size(1) != V5_OBS_SIZE:
            raise ValueError("Expected a public v5 observation, including visible history")
        # Canonical active order. No dependence on the order of bench or move slots.
        slots = obs[:, : 12 * 95].reshape(-1, 2, 6, 95)[:, :, :, 3]
        hist = obs[:, BASE_SIZE:-1].reshape(-1, 2, 6, HISTORY_MON_WIDTH)
        selected = torch.stack([((slots == i).unsqueeze(-1) * hist).sum(2) for i in (1, 2)], dim=2)
        ids = selected[:, :, :, :2].long()
        moves = self.move(base.move_emb(ids)) * (ids > 0).unsqueeze(-1)
        extra = torch.cat((moves.flatten(1), selected[:, :, :, 2:].flatten(1), obs[:, -1:]), 1)
        if not self.history:
            extra = torch.zeros_like(extra)
        correction = self.delta(torch.cat((enc.context, extra), 1))
        return replace(enc, context=enc.context + correction)

    def save(self, path: Path, model_digest: str, schema_digest: str):
        torch.save(
            dict(
                adapter_version=1,
                width=self.width,
                hidden=self.hidden,
                history=self.history,
                base=model_digest,
                schema=schema_digest,
                state=self.state_dict(),
            ),
            path,
        )

    @classmethod
    def load(cls, path: Path, model_digest: str, schema_digest: str):
        data = torch.load(path, map_location="cpu", weights_only=True)
        if (data["adapter_version"], data["base"], data["schema"]) != (
            1,
            model_digest,
            schema_digest,
        ):
            raise ValueError("Adapter checkpoint does not match base or public encoder")
        adapter = cls(data["width"], history=data["history"], hidden=data["hidden"])
        adapter.load_state_dict(data["state"])
        return adapter.eval()
