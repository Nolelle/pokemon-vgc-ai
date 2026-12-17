"""How often does a single matched outcome distinguish alternatives?"""

import json
from pathlib import Path
import numpy as np


def measure(rows):
    y = np.array([r["terminal"] for r in rows])
    assert y.shape == (len(rows), 10, 4)
    differences = y[:, :, 1:] - y[:, :, :1]
    first, last = [np.sign(part.mean(1)) for part in np.split(differences, 2, axis=1)]
    resolved = (first != 0) & (last != 0)
    # Select largest predicted gain using only the one-turn values.
    v = np.array([r["value"] for r in rows])
    choice = v.argmax(1)
    delta = y[np.arange(len(rows)), :, choice] - y[:, :, 0]
    out = dict(
        positions=len(rows),
        same_single=float((differences == 0).mean()),
        resolved=int(resolved.sum()),
        comparisons=int(first.size),
        agreement=float((first[resolved] == last[resolved]).mean()),
        single_mean=float(delta.mean()),
        within_variance=float(delta.var(axis=1, ddof=1).mean()),
    )
    return out


if __name__ == "__main__":
    folder = Path("runs/v5c_actions")
    rows = []
    for seed in (12600000, 12700000):
        data = json.loads((folder / f"{seed}_256_8_10.json").read_text())
        assert data["identity"]["training_seed"] == seed and len(data["rows"]) == 256
        rows.extend(data["rows"])
    print(measure(rows))
