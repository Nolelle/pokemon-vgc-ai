"""Grade moves turn by turn (generalized advantage estimation) instead of only by the result."""

from __future__ import annotations

import numpy as np
import torch


def advantages(rows, lam: float) -> torch.Tensor:
    """Return each move row's advantage, undiscounted, with the result as the only reward.

    `rows` comes from a collector: one player's rows in one game appear in the order played.
    lam=1 is exactly result minus value; lam=0 is the change in value up to the next decision.
    """
    if not 0 <= lam <= 1:
        raise ValueError("lambda must be between 0 and 1")
    value, target = (rows[k].double().numpy() for k in ("value", "target"))
    key = rows["game"].numpy().astype(np.int64) * 2 + rows["side"].numpy()
    order = np.argsort(key, kind="stable")
    v, y, k = value[order], target[order], key[order]
    last = np.append(k[1:] != k[:-1], True)
    if (y[:-1] != y[1:])[~last[:-1]].any():
        raise ValueError("One player's rows disagree about the result")
    after = np.where(last, y, np.append(v[1:], 0.0))
    delta, out, run = after - v, np.empty(len(v)), 0.0
    for t in range(len(v) - 1, -1, -1):
        run = delta[t] + (0.0 if last[t] else lam * run)
        out[t] = run
    result = np.empty(len(v))
    result[order] = out
    return torch.from_numpy(result).float()
