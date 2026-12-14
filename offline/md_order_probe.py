"""Can visible prior order predict which of two same-base-priority moves executes first?

Labels are formed only from events AFTER the input cutoff. No suffix or future move is
fed to the predictor. The estimand is conditional on observing both eligible moves.
"""

from __future__ import annotations

import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import torch
from torch import nn

from offline import audit_ladder_decisions as audit
from offline.evaluate_md_waves import CHAMP, digest
from offline.md_v5_calibration import decisions
from selfplay.train_v5_adapter import encode
from selfplay.v5_rollouts import ROOT, readiness
from vgc.damage import to_id
from vgc.data import load_moves
from vgc.rl.history_adapter import BASE_SIZE
from vgc.rl.public_history import HISTORY_MON_WIDTH, ORDER_START
from vgc.rl.rust_policy import load_rust_policy


def labels(lines, side):
    """Only an original occupant's first ordinary action before departure is eligible."""
    actions = {}
    invalid = set()
    for n, line in enumerate(lines):
        msg = line.split("|")
        if len(msg) < 2:
            continue
        if msg[1] in ("turn", "upkeep", "win", "tie"):
            break
        if len(msg) < 3:
            continue
        pos = msg[2].partition(":")[0]
        if msg[1] in ("switch", "drag", "cant", "faint"):
            invalid.add(pos)
        if msg[1] == "swap":
            invalid.update((pos[:2] + "a", pos[:2] + "b"))
        if msg[1] != "move" or pos in actions or pos in invalid:
            continue
        move = load_moves().get(to_id(msg[3]))
        if not move or any(s.startswith("[from]") for s in msg[4:]):
            invalid.add(pos)
            continue
        actions[pos] = (n, move["priority"])
    for i in (0, 1):
        for j in (0, 1):
            a = actions.get(f"p{side + 1}" + "ab"[i])
            b = actions.get(f"p{2 - side}" + "ab"[j])
            if a and b and a[1] == b[1]:
                yield i, j, int(a[0] < b[0])


def simulated(group):
    meta = json.loads((ROOT / "rollouts.json").read_text())
    for k in range(meta[group]):
        path = ROOT / f"{group}_{k:04}.npz"
        rows = next(encode([path]))
        with np.load(path) as data:
            lines = data["lines"]
            ids = data["game"]
            p1 = np.where(data["side"] == 0)[0]
        # The next player request can be a mid-turn replacement. Stop at that
        # cutoff as well, so no replacement can be mistaken for an original actor.
        prev = {}
        for idx in p1:
            g = int(ids[idx])
            if g in prev:
                old = prev[g]
                if lines[old] and lines[old].splitlines()[-1].startswith("|turn|"):
                    yield (k, g), rows["obs"][old], list(labels(lines[idx].splitlines(), 0))
            prev[g] = idx


def historical():
    args = SimpleNamespace(
        ladder_log=Path("runs/ladder.jsonl"), sessions=audit.SESSIONS, game=None, outcome="all"
    )
    refs = iter(decisions())
    for game, _ in audit.select_games(args):
        b = audit.read_json(game["state_replay_path"])
        for n, d in enumerate(b["decisions"]):
            if d["phase"] != "move":
                continue
            row = next(refs)
            if (row["tag"], row["turn"]) != (b["battle_tag"], d["turn"]):
                raise ValueError("Label misalignment")
            # Match simulated censoring, including dropped terminal exchanges.
            if n + 1 == len(b["decisions"]):
                continue
            end = b["decisions"][n + 1]["observation_cutoff"]
            future = ("|".join(m) for m in b["messages"][d["observation_cutoff"] : end])
            yield (
                row["tag"],
                torch.from_numpy(row["obs"]),
                list(labels(future, int(b["player_side"] == "p2"))),
            )


@torch.no_grad()
def features(base, rows, baseline=None):
    inputs = []
    game_ids = {}
    matrix = []
    targets = []
    groups = []

    def flush():
        x = torch.stack([r[1] for r in inputs])
        enc = base.encode_board(x[:, :BASE_SIZE])
        h = x[:, BASE_SIZE:-1].reshape(-1, 12, HISTORY_MON_WIDTH)
        slots = x[:, : 12 * 95].reshape(-1, 12, 95)[:, :, 3]
        order = torch.stack(
            [
                (h[:, :6, ORDER_START : ORDER_START + 4] * (slots[:, :6] == a).unsqueeze(-1)).sum(1)
                for a in (1, 2)
            ],
            1,
        )
        own = torch.stack((enc.active0, enc.active1), 1)
        foe = torch.stack((enc.foe0, enc.foe1), 1)
        indices = []
        for k, (game, _, ys) in enumerate(inputs):
            for a, b, y in ys:
                groups.append(game_ids.setdefault(game, len(game_ids)))
                indices.append((k, a, b))
                targets.append(y)
        k, a, b = torch.tensor(indices).T
        if baseline is not None:
            # Field follows the board and two 20-value side records.
            room = x[k, 12 * 95 + 2 * 20 + 13].bool()
            normal, reverse = order[k, a, b], order[k, a, b + 2]
            same = torch.where(room, reverse, normal)
            other = torch.where(room, normal, reverse)
            prior = torch.where(same != 0, same, -other)
            observed = prior != 0
            correct = (prior > 0) == torch.tensor(targets[-len(k) :]).bool()
            baseline["events"] += int(observed.sum())
            baseline["correct"] += int((correct & observed).sum())
        matrix.append(
            torch.cat(
                (
                    enc.context[k],
                    own[k, a],
                    foe[k, b],
                    order[k, a, b, None],
                    order[k, a, b + 2, None],
                ),
                1,
            )
        )
        inputs.clear()

    for item in rows:
        if item[2]:
            inputs.append(item)
        if len(inputs) == 256:
            flush()
    if inputs:
        flush()
    return torch.cat(matrix), torch.tensor(targets, dtype=torch.float32), torch.tensor(groups)


def fit(data, masked, seed):
    x, y, _ = data
    torch.manual_seed(seed)
    # Shared normalization from the training split. The two added features are
    # signed order indicators, separate for normal and reversed turn order.
    model = nn.Sequential(nn.Linear(x.size(1), 64), nn.SiLU(), nn.Linear(64, 1))
    opt = torch.optim.AdamW(model.parameters(), lr=0.001)
    for _ in range(5):
        for idx in torch.randperm(len(x)).split(256):
            batch = x[idx]
            if masked:
                batch[:, -2:] = 0
            loss = nn.functional.binary_cross_entropy_with_logits(model(batch).flatten(), y[idx])
            opt.zero_grad()
            loss.backward()
            opt.step()
    return model.eval()


@torch.no_grad()
def evaluate(data, models):
    x, y, g = data
    masked = x.clone()
    masked[:, -2:] = 0
    probs = torch.stack(
        [m(z).flatten().sigmoid() for m, z in zip(models, (masked, x), strict=True)], 1
    )
    report = {}
    seen = x[:, -2:].ne(0).any(1)
    for label, idx in (
        ("overall", torch.ones_like(seen)),
        ("prior_order", seen),
        ("no_order", ~seen),
    ):
        err = (probs[idx] - y[idx, None]).square()
        grouped = defaultdict(list)
        for group, pair in zip(g[idx].tolist(), err.tolist(), strict=True):
            grouped[group].append(pair[1] - pair[0])
        delta = np.array([np.mean(d) for d in grouped.values()])
        half = 1.96 * delta.std(ddof=1) / len(delta) ** 0.5
        report[label] = dict(
            events=len(err),
            games=len(delta),
            brier=err.mean(0).tolist(),
            accuracy=((probs[idx] >= 0.5) == y[idx, None]).float().mean(0).tolist(),
            game_delta=delta.mean(),
            approx_ci95=[delta.mean() - half, delta.mean() + half],
        )
    return report


def evidence():
    args = SimpleNamespace(
        ladder_log=Path("runs/ladder.jsonl"), sessions=audit.SESSIONS, game=None, outcome="all"
    )
    batches = {p.name: digest(p) for p in sorted(ROOT.glob("*.npz"))}
    reference = json.loads((ROOT.parent / "v5_128/settings.json").read_text())
    encoder = digest(Path("src/vgc/rl/public_history.py"))
    if batches != reference["batches"] or encoder != reference["schema"]:
        raise ValueError("Different data or public history from original paired evaluation")
    return dict(
        encoder=encoder,
        rollouts=digest(ROOT / "rollouts.json"),
        batches=batches,
        reference=digest(Path("runs/md_decisions.jsonl")),
        replay={
            g["battle_tag"]: digest(Path(g["state_replay_path"]))
            for g, _ in audit.select_games(args)
        },
        sources={
            str(p): digest(p)
            for p in (
                Path("offline/md_v5_calibration.py"),
                Path("selfplay/train_v5_adapter.py"),
                Path("src/vgc/rl/rust_policy.py"),
            )
        },
    )


def main():
    readiness()
    torch.set_num_threads(1)
    base = load_rust_policy(CHAMP).requires_grad_(False)
    identity = evidence()
    train = features(base, simulated("train"))
    prior = {name: dict(events=0, correct=0) for name in ("test", "historical")}
    test = features(base, simulated("test"), prior["test"])
    live = features(base, historical(), prior["historical"])
    mean = train[0][:, :-2].mean(0)
    std = train[0][:, :-2].std(0).clamp_min(0.0001)
    for x, _, _ in (train, test, live):
        x[:, :-2].sub_(mean).div_(std)

    def run(seed):
        models = [fit(train, m, seed) for m in (True, False)]
        return dict(
            seed=seed,
            test=evaluate(test, models),
            historical=evaluate(live, models),
            test_mask_same_weights=evaluate(test, [models[1], models[1]]),
            historical_mask_same_weights=evaluate(live, [models[1], models[1]]),
        )

    first = run(121650)
    result = dict(
        training_events=len(train[0]),
        repeat_prior=prior,
        evidence=identity,
        checkpoint=digest(CHAMP),
        source=digest(Path(__file__)),
        **first,
        repeats=[run(s) for s in (121651, 121652)],
    )
    print(json.dumps(result, indent=2))
    (ROOT.parent / "order_probe.json").write_text(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
