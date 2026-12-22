"""Train a separate V5 student on the independently qualified public selective blend."""

import argparse
from functools import partial
import json
from pathlib import Path
from unittest.mock import patch

import numpy as np
import torch

from offline import v5_selective as selective, v5_midgame as mid
from selfplay import v5_teacher as t, v5_teacher_data as data

OUT = Path("runs/v5_combined_teacher")
EVIDENCE = Path("runs/v5_final_search/summary.json")
SEED = 101260000
BUDGET = data.SearchBudget(worlds=10, actions=8, seeds=4, iterations=2000, rollout_turns=1)
COUNT = 16
BASE_SEARCH = data.PublicGame.search
BASE_CHOOSE = selective.choose


def teacher_search(game, side, policy, rng):
    """Expose the actual blend solver's entire soft distribution, before sampling."""
    seed = int(rng.integers(0, 2**31))
    raw = mid.raw_first(game, side, policy)
    captured = {}

    def capture(result, audit, *args):
        choice = BASE_CHOOSE(result, audit, *args)
        captured[len(captured)] = (result, audit)
        return choice

    with (
        patch.object(data.PublicGame, "search", BASE_SEARCH),
        patch.object(
            data,
            "search_public_rust",
            partial(selective.search.search_public_rust, min_prior_prob=0.0),
        ),
        patch.object(selective, "choose", capture),
    ):
        choices, detail = selective.decisions(game, side, policy, seed, raw)
    # Identify the blend by the fixed order of the selective solver and verify every
    # probability and row before releasing a label.
    if tuple(choices) != selective.ARMS or len(captured) != len(choices):
        raise ValueError("Selective solver order changed")
    result, audit = list(captured.values())[selective.ARMS.index("blend3")]
    expected = choices["blend3"]
    if (
        data.map_search_result(game, side, result, audit) != expected["mapped"]
        or list(result.actions) != detail["shortlist"]
        or result.value != expected["value"]
    ):
        raise ValueError("Teacher does not match qualified search")
    return result, audit


def setup():
    torch.set_num_threads(1)
    t.readiness()
    train, test = t.load_pools()
    evidence = json.loads(EVIDENCE.read_text())
    winner = evidence["10"]["10xblend"]
    if (
        "10xblend" not in evidence["qualified"]
        or winner["adjusted"][0] <= 0
        or winner["diff"]["gain"] < 0.005
        or evidence["n"] != 1536
        or t.digest(mid.CHECKPOINT) != mid.LADDER_SHA256
    ):
        raise ValueError("No confirmed teacher")
    paths = [
        Path(__file__),
        Path(t.__file__),
        Path(data.__file__),
        Path(selective.__file__),
        Path(selective.search.__file__),
        Path("src/vgc/rl/v5_live.py"),
        Path("selfplay/v53_rollout.py"),
        Path("selfplay/train_v53.py"),
        Path("data/usage/set_priors.json"),
        EVIDENCE,
    ]
    plan = dict(
        teacher="10xblend",
        min_prior_prob=0,
        shortlist=3,
        blend=0.5,
        budget=vars(BUDGET),
        checkpoint=mid.LADDER_SHA256,
        train=t.json_digest(train),
        test=t.json_digest(test),
        base_seed=SEED,
        games_per_batch=8,
        batches=COUNT,
        max_labels_per_batch=64,
        repeats=2,
        sources={str(p): t.digest(p) for p in paths},
    )
    OUT.mkdir(parents=True, exist_ok=True)
    return train, plan


def label(index, train, plan, policy):
    seed = SEED + index * 100
    folder = OUT / f"batch{index:02}"
    folder.mkdir(exist_ok=True)
    path = folder / "labels.pt"
    if path.exists():
        stored = torch.load(path, map_location="cpu", weights_only=True)
        if stored["plan"] != plan or stored["index"] != index:
            raise ValueError("Stale labels")
        return
    torch.manual_seed(seed)
    schedule = t.game_schedule(train, 8, seed)
    turns, preview = t.collect(policy.model, train, 8, seed, "cpu")
    with patch.object(data.PublicGame, "search", teacher_search):
        records, counts = data.label_replay(
            policy,
            train,
            schedule,
            turns,
            preview,
            seed=seed + 1,
            max_roots=64,
            repeats=2,
            budget=BUDGET,
        )
    t.atomic(
        dict(
            plan=plan,
            index=index,
            schedule=schedule,
            turns=turns,
            preview=preview,
            records=t.pack_records(records),
            counts=counts,
        ),
        path,
    )
    print("Saved", index, counts, flush=True)


def fit(train, plan):
    torch.manual_seed(SEED)
    batches = []
    labels = []
    files = {}
    for i in range(COUNT):
        path = OUT / f"batch{i:02}" / "labels.pt"
        b = torch.load(path, map_location="cpu", weights_only=True)
        if (
            b["plan"] != plan
            or b["index"] != i
            or b["schedule"] != t.game_schedule(train, 8, SEED + i * 100)
        ):
            raise ValueError("Label source drift")
        files[str(path)] = t.digest(path)
        for r in b["records"]:
            target = r["target"]
            torch.testing.assert_close(target["obs"], b["turns"]["obs"][r["row"]], rtol=0, atol=0)
            if (
                len(r["trials"]) != 2
                or not 0 < r["weight"] <= 1.000001
                or not np.isclose(float(target["probabilities"].sum()), 1)
            ):
                raise ValueError("Invalid label")
            r["target"] = {
                k: v.numpy() if isinstance(v, torch.Tensor) else v for k, v in target.items()
            }
            labels.append(r)
        batches.append(b)
    plan = dict(plan, labels=files)

    def concat(key):
        return {k: torch.cat([b[key][k] for b in batches]) for k in batches[0][key]}

    turns = concat("turns")
    preview = concat("preview")
    source = torch.load(mid.CHECKPOINT, map_location="cpu", weights_only=True)
    stats = dict(
        games=COUNT * 8,
        labels=len(labels),
        search_calls=sum(b["counts"]["search_calls"] for b in batches),
    )
    for name in ("control", "student"):
        model = t.load_parent(mid.CHECKPOINT).requires_grad_(True)
        opt = t.continuation_optimizer(model.model, source)
        if name == "control":
            metrics = t.update(model.model, opt, "v53", turns, preview, SEED, "cpu")
        else:
            metrics = t.train_distill(model, opt, labels, SEED)
        if metrics["steps"] != 8:
            raise ValueError("Unequal optimizer budget")
        path = OUT / f"{name}.pt"
        t.save_policy(model, path, plan, f"C-{name}", metrics)
        reloaded = t.load_live_rust_policy(path, device="cpu", auto_expand_dex=False)
        for k, v in model.model.state_dict().items():
            torch.testing.assert_close(v, reloaded.model.state_dict()[k], atol=0, rtol=0)
        stats[name] = dict(metrics, sha256=t.digest(path))
    t.save_json(OUT / "training.json", dict(stats=stats, plan=plan))
    print(stats)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=["label", "fit"])
    p.add_argument("--worker", type=int, default=0)
    p.add_argument("--stop", type=int, default=COUNT)
    args = p.parse_args()
    train, plan = setup()
    if args.operation == "label":
        parent = t.load_parent(mid.CHECKPOINT)
        for i in range(args.worker, args.stop, 4):
            label(i, train, plan, parent)
    else:
        fit(train, plan)


if __name__ == "__main__":
    main()
