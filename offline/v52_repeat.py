"""Confirm fixed V5.2 scores on unused games and compare greedy and sampled action effects."""

from __future__ import annotations

import json
from pathlib import Path

import torch

from offline.arena_v52 import challenger
from offline.evaluate_md_waves import digest
from offline.v52_audit import ROOT, OLD, load, readiness, actor, archived, interval
from offline.v52_continue import outcomes
from selfplay.v52_pairs import PUBLIC, make
from selfplay.train_v52 import measure


@torch.no_grad()
def assess(rows, previous, player):
    x = {k: torch.stack([r[k] for r in rows]) for k in PUBLIC}
    scores = torch.stack([r["scores"] for r in rows]).mean(1)
    slots = torch.tensor([r["slot"] for r in rows])
    options = torch.tensor([r["options"] for r in rows])
    delta = previous(x)
    values = torch.stack([head(x) for head in player.heads]).mean(0)
    pair = values[torch.arange(len(rows)), slots].gather(1, options)
    pred = (pair[:, 0] - pair[:, 1]).tanh()
    prob = []
    batch = None
    for j, row in enumerate(rows):
        if row["batch"] != batch:
            batch = row["batch"]
            source = archived("dev", batch)
        i, s = row["row"], row["slot"]
        logits = (source["logits"][i, s] + delta[j, s]).masked_fill(
            ~source["masks"][i, s], -torch.inf
        )
        if logits.topk(2).indices.tolist() != row["options"]:
            raise ValueError("Recorded options differ")
        p = logits.softmax(-1)[options[j]]
        prob.append(float(p[0] - p[1]))
    shift = torch.tensor(prob) * (pred < 0)
    gain = shift * (scores[:, 1] - scores[:, 0])
    return dict(
        greedy=measure(pred, scores),
        sampled=interval(gain.double().numpy(), range(len(rows))),
        mean_mass_shift=float(shift.mean()),
        zero_mse=float((scores[:, 1] - scores[:, 0]).square().mean()),
    )


@torch.no_grad()
def main():
    readiness()
    torch.set_num_threads(1)
    model, sha = load(OLD, "C", 8192)
    prev = actor(model, 5101)
    player = challenger(model, prev, sha, "context")
    audit = json.loads((ROOT / "audit_32_0.json").read_text())["records"]
    initial = torch.load(ROOT / "dev_pairs.pt", map_location="cpu", weights_only=True)["rows"]
    if max(r["batch"] for r in initial) >= 8:
        raise ValueError("Unexpected overlap with confirmation")
    rows = []
    cases = []
    for k in range(8, 16):
        if len(rows) >= 256:
            break
        exclude = {r["game"] for r in audit if r["batch"] == k}
        roots, examples = make(model, prev, "dev", k, exclude, 256 - len(rows))
        rows.extend(examples)
        cases.extend(roots)
    if not rows or len({(r["batch"], r["game"]) for r in rows}) != len(rows):
        raise ValueError("Repeated games")
    print("Confirmation positions", len(rows), flush=True)
    future = load(OLD, "C", 8192)[0].to("mps")
    results = outcomes(future, cases, 16, 12179000)
    for row, value in zip(rows, results, strict=True):
        row["scores"] = torch.from_numpy(value.copy())
    torch.save(dict(rows=rows, seed=12179000, source=digest(Path(__file__))), ROOT / "repeat.pt")
    report = {
        key: assess(group, prev, player)
        for key, group in [("initial", initial), ("repeat", rows), ("combined", initial + rows)]
    }
    print(report, flush=True)
    (ROOT / "repeat.json").write_text(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
