"""Secondary experiment changing update count while keeping the teacher data fixed."""

import argparse
import json
from unittest.mock import patch

import torch
from selfplay.v5_scale import OUT as SOURCE, SEED, COUNT, pilot, setup, arena, t

OUT = SOURCE / "updates32"
MATCHES = (("student", "parent"), ("student", "control"), ("control", "parent"))


def inputs():
    with patch.multiple(pilot, OUT=SOURCE, SEED=SEED, COUNT=COUNT):
        train, original = setup()
    prior = json.loads((SOURCE / "training.json").read_text())
    files = prior["plan"]["labels"]
    if prior["plan"] != dict(original, labels=files) or len(files) != COUNT:
        raise ValueError("Original training plan changed")
    plan = dict(
        prior["plan"],
        updates=32,
        waves=4,
        source32=t.digest(__file__),
        control="on-policy redraw each wave on identical team and simulator schedule",
    )
    return train, plan


def fit():
    train, plan = inputs()
    OUT.mkdir(exist_ok=True)
    source = torch.load(pilot.mid.CHECKPOINT, map_location="cpu", weights_only=True)
    stats = dict(games=512, labels=0)
    for name in ("student", "control"):
        model = t.load_parent(pilot.mid.CHECKPOINT).requires_grad_(True)
        opt = t.continuation_optimizer(model.model, source)
        history = []
        for wave in range(4):
            labels = []
            batches = []
            for i in range(16 * wave, 16 * (wave + 1)):
                path = SOURCE / f"batch{i:02}" / "labels.pt"
                if t.digest(path) != plan["labels"][str(path)]:
                    raise ValueError("Frozen label mismatch")
                b = torch.load(path, map_location="cpu", weights_only=True)
                seed = SEED + i * 100
                if b["schedule"] != t.game_schedule(train, 8, seed):
                    raise ValueError("Unexpected schedule")
                if name == "student":
                    for row in b["records"]:
                        row["target"] = {
                            k: v.numpy() if isinstance(v, torch.Tensor) else v
                            for k, v in row["target"].items()
                        }
                        labels.append(row)
                else:
                    torch.manual_seed(seed)
                    model.eval()
                    batch = t.collect(model.model, train, 8, seed, "cpu")
                    if wave == 0:
                        for actual, key in zip(batch, ("turns", "preview"), strict=True):
                            torch.testing.assert_close(actual, b[key], rtol=0, atol=0)
                    batches.append(batch)
            step_seed = SEED + wave
            if name == "student":
                metrics = t.train_distill(model, opt, labels, step_seed)
                stats["labels"] += len(labels)
            else:
                turns, preview = [
                    {k: torch.cat([b[j][k] for b in batches]) for k in batches[0][j]}
                    for j in range(2)
                ]
                metrics = t.update(model.model, opt, "v53", turns, preview, step_seed, "cpu")
            if metrics["steps"] != 8:
                raise ValueError("Unequal step count")
            history.append(metrics)
            print(name, wave, metrics, flush=True)
        path = OUT / f"{name}.pt"
        t.save_policy(model, path, plan, f"C-{name}-32", dict(history=history))
        restored = t.load_live_rust_policy(path, device="cpu", auto_expand_dex=False)
        torch.testing.assert_close(
            model.model.state_dict(), restored.model.state_dict(), atol=0, rtol=0
        )
        stats[name] = dict(sha256=t.digest(path), history=history)
    t.save_json(OUT / "training.json", dict(plan=plan, stats=stats))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=("fit", "evaluate", "verify"))
    parser.add_argument("--match", type=int, choices=range(3), default=0)
    args = parser.parse_args()
    torch.set_num_threads(1)
    with patch.multiple(arena, OUT=OUT, SEED=SEED + 2000000, setup=inputs):
        if args.action == "fit":
            fit()
        elif args.action == "evaluate":
            arena.evaluate(MATCHES[args.match])
        else:
            summary = {}
            reference = None
            for match in MATCHES:
                stats, schedule = arena.evaluate(match, verify=True)
                if reference is not None and schedule != reference:
                    raise ValueError("Changed evaluation draws")
                reference = schedule
                summary["_vs_".join(match)] = stats
            t.save_json(OUT / "evaluation.json", summary)
