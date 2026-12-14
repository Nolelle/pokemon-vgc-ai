"""Fit matched order predictors on frozen policies and score common development games."""

from __future__ import annotations

import argparse
import itertools
import json
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch
from torch import nn

from offline.evaluate_md_waves import CHAMP, digest
from offline.md_order_probe import labels
from selfplay import v5_rollouts
from selfplay.train_v5_adapter import encode
from vgc.rl.order_policy import OrderPolicy, prior_order
from vgc.rl.public_history import V5_OBS_SIZE
from vgc.rl.rust_policy import RICH_MON_WIDTH, RICH_SIDE_WIDTH, load_rust_policy

_ARMS = ("A", "B", "C")
_DIRECT = "C_plus_direct_order"
_REPEAT = "repeat_or_reverse"
_PROBES = (*_ARMS, _DIRECT)
_ROOM = 12 * RICH_MON_WIDTH + 2 * RICH_SIDE_WIDTH + 13


@dataclass(frozen=True)
class Examples:
    boards: dict[str, torch.Tensor]
    order: torch.Tensor
    room: torch.Tensor
    target: torch.Tensor
    game: torch.Tensor
    total_games: int


def load_models(root, seed, games, device):
    champion, manifest = digest(CHAMP), digest(v5_rollouts.MANIFEST)
    models, hashes, reference = {}, {}, None
    for arm in _ARMS:
        path = root / arm / str(seed) / "latest.pt"
        saved = torch.load(path, map_location="cpu", weights_only=True)
        spec = saved["spec"]
        if (
            (spec["arm"], spec["seed"], spec["champion"], spec["manifest"])
            != (arm, seed, champion, manifest)
            or saved["history"][-1]["games"] != games
            or any(digest(Path(name)) != sha for name, sha in spec["source"].items())
        ):
            raise ValueError(f"Checkpoint identity mismatch for {path}")
        common = {key: value for key, value in spec.items() if key != "arm"}
        if reference is not None and common != reference:
            raise ValueError(f"Unmatched training settings for {path}")
        reference = common
        model = OrderPolicy(load_rust_policy(CHAMP), arm)
        model.load_state_dict(saved["model"])
        models[arm] = model.eval().requires_grad_(False).to(device)
        del saved
        hashes[arm] = digest(path)
    return models, hashes


def archived_training_batch(path):
    rows = next(encode([path]))
    with np.load(path, allow_pickle=False) as archive:
        lines = archive["lines"]
    target = torch.full((len(lines), 2, 2), -1.0)
    previous = {}
    for at in rows["side"].eq(0).nonzero().flatten().tolist():
        game = int(rows["game"][at])
        earlier = previous.get(game)
        previous[game] = at
        if earlier is None:
            continue
        prior_lines = lines[earlier].splitlines()
        if prior_lines and prior_lines[-1].startswith("|turn|"):
            for own, foe, faster in labels(lines[at].splitlines(), 0):
                target[earlier, own, foe] = faster
    return dict(rows, labels=target)


def development_batch(path):
    return torch.load(path, map_location="cpu", weights_only=True)


@torch.no_grad()
def features(paths, read_batch, models, device, batch_games):
    board_parts = {arm: [] for arm in _ARMS}
    order_parts, room_parts, targets, games = [], [], [], []
    game_offset = 0
    for path in paths:
        rows = read_batch(path)
        obs, outcomes, side, game = (rows[key] for key in ("obs", "labels", "side", "game"))
        if (
            obs.shape != (len(side), V5_OBS_SIZE)
            or outcomes.shape != (len(side), 2, 2)
            or game.shape != side.shape
            or not torch.all((outcomes == -1) | (outcomes == 0) | (outcomes == 1))
            or not torch.equal(game[side == 0].unique(), torch.arange(batch_games))
        ):
            raise ValueError(f"Invalid order data in {path}")
        eligible = (side == 0) & outcomes.ge(0).flatten(1).any(1)
        for idx in eligible.nonzero().flatten().split(256):
            if not len(idx):
                continue
            row, own, foe = outcomes[idx].ge(0).nonzero(as_tuple=True)
            x = obs[idx].float()
            order_parts.append(prior_order(x)[row, own, foe])
            room_parts.append(x[row, _ROOM].bool())
            targets.append(outcomes[idx[row], own, foe].float())
            games.append(game[idx[row]].long() + game_offset)
            x, row, own, foe = (tensor.to(device) for tensor in (x, row, own, foe))
            for arm, model in models.items():
                enc = model.encode_board(x)
                own_tokens = torch.stack((enc.active0, enc.active1), 1)
                foe_tokens = torch.stack((enc.foe0, enc.foe1), 1)
                board_parts[arm].append(
                    torch.cat((enc.context[row], own_tokens[row, own], foe_tokens[row, foe]), 1)
                    .float()
                    .cpu()
                )
        game_offset += batch_games
    if not targets:
        raise ValueError("No eligible order labels")
    return Examples(
        boards={arm: torch.cat(parts) for arm, parts in board_parts.items()},
        order=torch.cat(order_parts),
        room=torch.cat(room_parts),
        target=torch.cat(targets),
        game=torch.cat(games),
        total_games=game_offset,
    )


def fit(train, dev, seed, epochs):
    # Fit scaling on training only. Each arm follows the same scaling rule.
    scaling = {
        arm: (x.mean(0), x.std(0, unbiased=False).clamp_min(0.0001))
        for arm, x in train.boards.items()
    }
    width = train.boards["A"].size(1) + train.order.size(1)

    def inputs(data, probe, idx):
        arm = "C" if probe == _DIRECT else probe
        mean, std = scaling[arm]
        order = data.order[idx]
        if probe != _DIRECT:
            order = torch.zeros_like(order)
        return torch.cat(((data.boards[arm][idx] - mean) / std, order), dim=1)

    probes, optimizers = {}, {}
    for name in _PROBES:
        torch.manual_seed(seed)
        probes[name] = nn.Sequential(nn.Linear(width, 64), nn.SiLU(), nn.Linear(64, 1))
        optimizers[name] = torch.optim.AdamW(probes[name].parameters(), lr=0.001)
    generator = torch.Generator().manual_seed(seed)
    for _ in range(epochs):
        for idx in torch.randperm(len(train.target), generator=generator).split(256):
            for name, model in probes.items():
                opt = optimizers[name]
                opt.zero_grad(set_to_none=True)
                logit = model(inputs(train, name, idx)).squeeze(-1)
                nn.functional.binary_cross_entropy_with_logits(logit, train.target[idx]).backward()
                opt.step()
    with torch.no_grad():
        return {
            name: model.eval()(inputs(dev, name, slice(None))).squeeze(-1).sigmoid()
            for name, model in probes.items()
        }


def score_subset(dev, predictions, selected):
    group = dev.game[selected].numpy()
    games, inverse = np.unique(group, return_inverse=True)
    result = dict(events=len(group), games=len(games), metrics={}, paired_brier_delta={})
    if not len(group):
        return result

    y = dev.target[selected].numpy()
    count = np.bincount(inverse)
    game_errors = {}
    for name, p in predictions.items():
        p = p[selected].numpy()
        if not np.isfinite(p).all():
            raise ValueError(f"Nonfinite {name} predictions")
        err = np.square(p - y)
        game_errors[name] = np.bincount(inverse, weights=err) / count
        result["metrics"][name] = dict(
            brier=float(err.mean()),
            game_brier=float(game_errors[name].mean()),
            accuracy=float(np.mean((p >= 0.5) == y)),
        )
    for ref, model in itertools.combinations(predictions, 2):
        delta = game_errors[model] - game_errors[ref]
        mean = float(delta.mean())
        interval = None
        if len(games) > 1:
            half = 1.96 * float(delta.std(ddof=1)) / len(games) ** 0.5
            interval = [mean - half, mean + half]
        result["paired_brier_delta"][f"{model}_minus_{ref}"] = dict(mean=mean, approx_ci95=interval)
    return result


def score(dev, predictions):
    normal, reversed_room = dev.order.unbind(1)
    same = torch.where(dev.room, reversed_room, normal)
    other = torch.where(dev.room, normal, reversed_room)
    repeated = torch.where(same != 0, same, -other)
    available = repeated.ne(0)
    return dict(
        overall=score_subset(dev, predictions, torch.ones_like(available)),
        prior_order=score_subset(dev, {**predictions, _REPEAT: repeated.gt(0).float()}, available),
        no_prior=score_subset(dev, predictions, ~available),
        rule_coverage=dict(
            repeats=int(same.ne(0).sum()),
            reversals=int((same.eq(0) & other.ne(0)).sum()),
        ),
    )


def run(args):
    start = time.monotonic()
    torch.set_num_threads(args.threads)
    v5_rollouts.readiness()
    archive = json.loads((args.train_dir / "rollouts.json").read_text())
    if args.train_batches > archive["train"] or (
        archive["model"],
        archive["manifest"],
        archive["source"],
    ) != (digest(CHAMP), digest(v5_rollouts.MANIFEST), digest(Path(v5_rollouts.__file__))):
        raise ValueError("Archive identity or requested training count does not match")
    train_paths = [args.train_dir / f"train_{i:04d}.npz" for i in range(args.train_batches)]
    dev_dir = args.dev_dir or args.root / "dev"
    dev_paths = [dev_dir / f"{i:02d}.pt" for i in range(args.dev_batches)]
    models, checkpoints = load_models(args.root, args.seed, args.games, args.device)
    train = features(train_paths, archived_training_batch, models, args.device, archive["batch"])
    trained_features = time.monotonic()
    dev = features(dev_paths, development_batch, models, args.device, args.dev_batch_games)
    development_features = time.monotonic()
    del models
    probabilities = fit(train, dev, args.readout_seed, args.epochs)
    scored = score(dev, probabilities)
    report = dict(
        checkpoints=checkpoints,
        policy_training_games_per_arm=args.games,
        policy_seed=args.seed,
        readout_seed=args.readout_seed,
        readout_epochs=args.epochs,
        readout_train_games=train.total_games,
        readout_train_events=len(train.target),
        development_games=dev.total_games,
        encoder_device=args.device,
        threads=args.threads,
        durations_s=dict(
            load_and_train_features=trained_features - start,
            dev_features=development_features - trained_features,
            fit_and_score=time.monotonic() - development_features,
        ),
        train_batches={str(path): digest(path) for path in train_paths},
        dev_batches={str(path): digest(path) for path in dev_paths},
        source=digest(Path(__file__)),
        **scored,
    )
    output = args.output or args.root / f"readout_{args.seed}_{args.games}.json"
    with output.open("x") as f:
        json.dump(report, f, indent=2, allow_nan=False)
        f.write("\n")
    print(
        json.dumps(
            {"output": str(output), "durations_s": report["durations_s"], **scored}, indent=2
        )
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=Path("runs/v5_order_8192"))
    parser.add_argument("--train-dir", type=Path, default=v5_rollouts.ROOT)
    parser.add_argument("--dev-dir", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--games", type=int, default=8192)
    parser.add_argument("--seed", type=int, default=12131000)
    parser.add_argument("--readout-seed", type=int, default=121650)
    parser.add_argument("--train-batches", type=int, default=16)
    parser.add_argument("--dev-batches", type=int, default=16)
    parser.add_argument("--dev-batch-games", type=int, default=64)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--threads", type=int, default=1)
    parser.add_argument("--device", choices=("cpu", "mps"), default="mps")
    args = parser.parse_args()
    if (
        min(
            args.games,
            args.train_batches,
            args.dev_batches,
            args.dev_batch_games,
            args.epochs,
            args.threads,
        )
        < 1
    ):
        parser.error("Game, batch, epoch and thread counts must be positive")
    run(args)


if __name__ == "__main__":
    main()
