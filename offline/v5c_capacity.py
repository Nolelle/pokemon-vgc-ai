"""Compare held-out win prediction from fixed V5 C features on CPU."""

import hashlib
import json
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from selfplay.train_v5_extended import ROOT, SEEDS, readiness, save_json, settings, snapshot
from selfplay.v53_rollout import collect

OUT = Path("runs/v5c_capacity")
GAMES = 512
EVAL_SEEDS = (12941003, 12941004)
BOOTSTRAPS = 3000


class ResidualReadout(nn.Module):
    def __init__(self, head):
        super().__init__()
        self.head = head

    def forward(self, inputs):
        return inputs[:, -1:] + self.head(inputs[:, :-1])


@torch.no_grad()
def features(model, rows):
    xs, logits = [], []
    for x in rows["obs"].split(128):
        context = model.encode_board(x).context
        _, logit = model.value_from_context(context)
        xs.append(model.base.value_head[0](context))
        logits.append(logit)
    targets = (1 + rows["target"]) / 2
    games = rows["game"].long()
    assert set(games.tolist()) == set(range(GAMES))
    return torch.cat(xs), torch.cat(logits).unsqueeze(-1), targets, games


def fit(module, x, y, game):
    opt = torch.optim.AdamW(module.parameters(), lr=0.001, weight_decay=0.01)
    counts = torch.bincount(game)
    for _ in range(24):
        for idx in torch.randperm(len(y)).split(256):
            opt.zero_grad()
            errors = F.binary_cross_entropy_with_logits(
                module(x[idx]).flatten(), y[idx], reduction="none"
            )
            weight = counts[game[idx]].reciprocal()
            loss = (errors * weight).sum() / weight.sum()
            loss.backward()
            opt.step()
    return module.eval()


def score(logits, y, game):
    logits = logits.flatten()
    probs = logits.sigmoid()
    counts = torch.bincount(game)

    def per_game(values):
        return torch.zeros(GAMES).scatter_add_(0, game, values) / counts

    return dict(
        brier=per_game((probs - y).square()).tolist(),
        log_loss=per_game(F.binary_cross_entropy_with_logits(logits, y, reduction="none")).tolist(),
    )


def compare(results):
    sampled = np.random.default_rng(391).integers(GAMES, size=(BOOTSTRAPS, GAMES))
    table = {}
    for name in results:
        table[name] = {}
        for metric in ("brier", "log_loss"):
            losses = np.array(results[name][metric])
            current = np.array(results["existing"][metric])
            delta = (losses - current)[sampled].mean(1)
            table[name][metric] = [
                float(losses.mean()),
                *np.quantile(delta, [0.025, 0.975]).tolist(),
            ]
    return table


@torch.no_grad()
def collect_rows(model, pool, seed):
    rows, _ = collect(model, pool, GAMES, seed, "cpu")
    keep = (rows["opponent"] >= 0).all(-1)
    return {k: rows[k][keep] for k in ("obs", "target", "game")}


def main():
    torch.set_num_threads(1)
    readiness()
    OUT.mkdir(exist_ok=True)
    c, pools = settings(SEEDS[0])
    champion = snapshot(ROOT / str(SEEDS[0]), "A", 0, c, "cpu")
    train_rows = collect_rows(champion, pools["test"], EVAL_SEEDS[0])
    test_rows = collect_rows(champion, pools["expanded"], EVAL_SEEDS[1])
    for seed in SEEDS:
        c, _ = settings(seed)
        root = ROOT / str(seed)
        assert json.loads((root / "plan.json").read_text()) == c
        checkpoint = root / "C" / "policy_1500000.pt"
        model = snapshot(root, "C", 1500000, c, "cpu")
        train_context, train_logit, y, game = features(model, train_rows)
        test_context, test_logit, test_y, test_game = features(model, test_rows)
        width = train_context.shape[-1]
        torch.manual_seed(seed)
        affine = nn.Linear(1, 1)
        linear = nn.Linear(width, 1)
        with torch.no_grad():
            affine.weight.fill_(1)
            affine.bias.zero_()
            linear.load_state_dict(model.base.value_head[1].state_dict())
            torch.testing.assert_close(linear(test_context), test_logit)
        nonlinear = nn.Sequential(nn.Linear(width, 256), nn.SiLU(), nn.Linear(256, 1))
        with torch.no_grad():
            nonlinear[-1].weight.zero_()
            nonlinear[-1].bias.zero_()
        models = (
            ("affine", affine, train_logit, test_logit),
            ("linear", linear, train_context, test_context),
            ("nonlinear_residual", nonlinear, train_context, test_context),
        )
        scores = {"existing": score(test_logit, test_y, test_game)}
        fitted_brier = {"existing": float(np.mean(score(train_logit, y, game)["brier"]))}
        for name, head, train_x, test_x in models:
            # Add a learned residual to the saved value prediction for the larger head.
            chosen = head
            if name == "nonlinear_residual":
                train_x = torch.cat((train_x, train_logit), dim=1)
                test_x = torch.cat((test_x, test_logit), dim=1)
                chosen = ResidualReadout(head)
            fit(chosen, train_x, y, game)
            with torch.no_grad():
                scores[name] = score(chosen(test_x), test_y, test_game)
                fitted_brier[name] = float(np.mean(score(chosen(train_x), y, game)["brier"]))
        report = compare(scores)
        save_json(
            OUT / f"seed_{seed}.json",
            dict(
                checkpoint=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
                train_rows=len(y),
                test_rows=len(test_y),
                games_per_pool=GAMES,
                draws=EVAL_SEEDS,
                scores=scores,
                report=report,
                fitted_brier=fitted_brier,
            ),
        )
        print(seed, json.dumps(report), flush=True)


if __name__ == "__main__":
    main()
