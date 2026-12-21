"""Bounded matched PPO/public-world distillation pilot for V5 C depth checkpoints."""

from __future__ import annotations

import argparse
import copy
from dataclasses import asdict
import hashlib
import json
import math
from pathlib import Path
import time
from importlib.metadata import version

import numpy as np
import torch
from torch.nn import functional as F

from selfplay.train_v5_campaign import atomic, readiness, roster
from selfplay.train_v5_history_rate import CONTROL, optimizer
from selfplay.train_v53 import update
from selfplay.v53_rollout import collect
from selfplay.v5_teacher_data import SearchBudget, game_schedule, label_replay
from vgc.rl.v5_live import V5LivePolicy, load_live_rust_policy

TRAIN_META = CONTROL / "meta.json"
EVAL_BASE = Path("data/selfplay/md_evaluation_20261211")


def digest(path):
    with Path(path).open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def json_digest(obj):
    return hashlib.sha256(json.dumps(obj, sort_keys=True, allow_nan=False).encode()).hexdigest()


def save_json(path, obj):
    temp = path.with_suffix(".tmp")
    temp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n")
    temp.replace(path)


def load_pools():
    train = json.loads(TRAIN_META.read_text())["train"]
    # Expanded development pool was used by depth studies. Keep the final pool untouched.
    evaluation = [
        ((EVAL_BASE / row["file"]).read_text().strip(), 1)
        for row in json.loads((EVAL_BASE / "expanded_manifest.json").read_text())
    ]
    train_rosters = {roster(t) for t, _ in train}
    eval_rosters = {roster(t) for t, _ in evaluation}
    if train_rosters & eval_rosters or len(eval_rosters) != 48:
        raise ValueError("Training/evaluation roster split is invalid")
    return train, evaluation


def load_parent(checkpoint):
    parent = load_live_rust_policy(checkpoint, device="cpu", auto_expand_dex=False)
    if not isinstance(parent, V5LivePolicy) or not parent.expects_context_obs:
        raise ValueError("Pilot requires a V5 C checkpoint")
    if parent.arm_label not in ("C", "C-d6", "C-d8") or parent.move_scale != 0.1:
        raise ValueError("Pilot requires the C history-move scaling")
    if parent.layers not in (6, 8):
        raise ValueError("Pilot requires six or eight layers")
    return parent


def continuation_optimizer(model, source):
    """Recreate the depth trainer's parameter groups, preserving Adam moments if present."""
    opt = optimizer(model)
    if model.base.layers == 8 and "depth" in source and "optimizer" in source:
        new = [
            parameter for block in model.base.board.layers[6:] for parameter in block.parameters()
        ]
        extra_ids = {id(p) for p in new}
        group = opt.param_groups[0]
        group["params"] = [p for p in group["params"] if id(p) not in extra_ids]
        opt.add_param_group(dict(params=new, lr=group["lr"]))
    if "optimizer" in source:
        opt.load_state_dict(copy.deepcopy(source["optimizer"]))
    return opt


def pack_records(records):
    """Save the public observations and mapped targets in a weights-only-loadable artifact."""
    return [
        {
            **record,
            "target": {
                k: torch.from_numpy(v) if isinstance(v, np.ndarray) else v
                for k, v in record["target"].items()
            },
        }
        for record in records
    ]


def train_distill(policy, opt, records, seed):
    """Fit whole legal joint probabilities, weighted by independent future-draw agreement."""
    indices = torch.randperm(
        len(records), generator=torch.Generator().manual_seed(seed)
    ).tensor_split(8)
    stats = []
    for idx in indices:
        batch = [records[int(i)] for i in idx]
        targets = [r["target"] for r in batch]
        weights = torch.tensor([r["weight"] for r in batch], device=policy.device)
        obs = torch.from_numpy(np.stack([r["obs"] for r in targets])).to(policy.device)
        enc = policy.encode_board(obs)
        mask0 = torch.from_numpy(np.stack([r["mask0"] for r in targets])).to(policy.device)
        log0 = F.log_softmax(policy.slot0_logits(enc).masked_fill(~mask0, -torch.inf), 1)
        roots = torch.arange(len(batch), device=policy.device).repeat_interleave(
            torch.tensor([len(r["pairs"]) for r in targets], device=policy.device)
        )
        pairs = torch.from_numpy(np.concatenate([r["pairs"] for r in targets])).to(policy.device)
        mask1 = torch.from_numpy(np.concatenate([r["mask1"] for r in targets])).to(policy.device)
        p = torch.from_numpy(np.concatenate([r["probabilities"] for r in targets])).to(
            policy.device
        )
        if (
            not mask0[roots, pairs[:, 0]].all()
            or not mask1.gather(1, pairs[:, 1:]).all()
            or not torch.isfinite(p).all()
            or (p <= 0).any()
        ):
            raise ValueError("Invalid sparse joint supervision")
        log1 = F.log_softmax(
            policy.slot1_logits(enc.index(roots), pairs[:, 0]).masked_fill(~mask1, -torch.inf), 1
        )
        joint_lp = log0[roots, pairs[:, 0]] + log1.gather(1, pairs[:, 1:])[:, 0]
        # Soft-label cross entropy. The probability of each candidate pair is
        # normalized using every legal action at each stage, as in policy inference.
        policy_loss = -(p * joint_lp * weights[roots]).sum() / len(batch)
        _, value_logits = policy.value_from_context(enc.context)
        y = torch.tensor([(r["value"] + 1.0) / 2.0 for r in targets], device=policy.device)
        value_loss = (
            F.binary_cross_entropy_with_logits(value_logits, y, reduction="none") * weights
        ).mean()
        total = policy_loss + 0.5 * value_loss
        opt.zero_grad(set_to_none=True)
        total.backward()
        norm = torch.nn.utils.clip_grad_norm_(policy.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        stats.append([float(t.detach()) for t in (total, policy_loss, value_loss, norm)])
    averages = np.asarray(stats).mean(0).tolist()
    if not all(math.isfinite(v) for v in averages):
        raise ValueError("Non-finite distillation statistics")
    return dict(
        steps=len(stats),
        decisions=len(records),
        effective_weight=sum(r["weight"] for r in records),
        **dict(zip(("loss", "policy_loss", "value_loss", "gradient"), averages, strict=True)),
    )


def save_policy(policy, path, plan, label, stats):
    atomic(
        dict(
            rust_policy_version=5,
            arm="C",
            label=label,
            move_scale=0.1,
            format_id=policy.format_id,
            model=policy.model.state_dict(),
            plan=plan,
            stats=stats,
        ),
        path,
    )


def plan_for(args, train, evaluation, parent, budget):
    paths = (
        Path(__file__),
        Path("selfplay/v5_teacher_data.py"),
        Path("offline/v5_teacher_arena.py"),
        Path("selfplay/v53_rollout.py"),
        Path("selfplay/train_v53.py"),
        Path("selfplay/train_v5_history_rate.py"),
        Path("src/vgc/rl/v5_live.py"),
        Path("src/vgc/rl/rust_search.py"),
        Path("src/vgc/rl/context_order.py"),
        Path("data/champions/mechanics_catalog.json"),
        Path("data/usage/set_priors.json"),
    )
    return dict(
        teacher_contract="public_v5_context_order_same_ppo_replay_v1",
        checkpoint=str(args.checkpoint.resolve()),
        checkpoint_sha256=digest(args.checkpoint),
        depth=parent.layers,
        source_arm=parent.arm_label,
        move_scale=parent.move_scale,
        source_games=parent.games,
        seed=args.seed,
        teacher_seed=args.seed + 1,
        evaluate_seed=args.seed + 2,
        train_games=args.train_games,
        max_roots=args.max_roots,
        teacher_repeats=args.teacher_repeats,
        eval_pairs=args.eval_pairs,
        search=asdict(budget),
        device="cpu",
        torch=str(torch.__version__),
        pikapro=version("pikapro"),
        train_pool_sha256=json_digest(train),
        eval_pool_sha256=json_digest(evaluation),
        eval_pool="expanded development",
        train_rosters=len({roster(t) for t, _ in train}),
        eval_rosters=len({roster(t) for t, _ in evaluation}),
        sources={str(p): digest(p) for p in paths},
    )


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=17260000)
    parser.add_argument("--train-games", type=int, default=16)
    parser.add_argument("--max-roots", type=int, default=64)
    parser.add_argument("--teacher-repeats", type=int, default=2)
    parser.add_argument("--eval-pairs", type=int, default=8)
    parser.add_argument("--worlds", type=int, default=4)
    parser.add_argument("--actions", type=int, default=4)
    parser.add_argument("--seeds", type=int, default=2, help="Future randomness draws per search")
    parser.add_argument("--iterations", type=int, default=2000)
    parser.add_argument("--rollout-turns", type=int, default=1)
    parser.add_argument("--dry-run", action="store_true")
    args = parser.parse_args(argv)
    if not (
        8 <= args.train_games <= 128
        and 8 <= args.max_roots <= 1024
        and 2 <= args.teacher_repeats <= 4
        and 1 <= args.eval_pairs <= 128
        and args.seed >= 0
    ):
        parser.error("Pilot bounds: 8–128 train games, 8–1024 roots, 2–4 repeats, 1–128 pairs")
    budget = SearchBudget(
        args.worlds, args.actions, args.seeds, args.iterations, args.rollout_turns
    )
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    readiness()
    train, evaluation = load_pools()
    parent = load_parent(args.checkpoint)
    plan = plan_for(args, train, evaluation, parent, budget)
    print(json.dumps(plan, indent=2), flush=True)
    if args.dry_run:
        return
    # A changed/incomplete run is never overwritten. Use a fresh output folder.
    args.out.mkdir(parents=True, exist_ok=False)
    save_json(args.out / "plan.json", plan)
    source = torch.load(args.checkpoint, map_location="cpu", weights_only=True)
    schedule = game_schedule(train, args.train_games, args.seed)
    start = time.monotonic()
    r, pv = collect(parent.model, train, args.train_games, args.seed, "cpu")
    collect_seconds = time.monotonic() - start
    atomic(dict(plan=plan, schedule=schedule, turns=r, preview=pv), args.out / "trajectory.pt")
    replay_start = time.monotonic()
    records, counts = label_replay(
        parent,
        train,
        schedule,
        r,
        pv,
        seed=plan["teacher_seed"],
        max_roots=args.max_roots,
        repeats=args.teacher_repeats,
        budget=budget,
    )
    replay_seconds = time.monotonic() - replay_start
    atomic(
        dict(plan=plan, schedule=schedule, counts=counts, records=pack_records(records)),
        args.out / "teacher.pt",
    )
    fingerprint = hashlib.sha256(
        r["actions"].numpy().tobytes() + pv["actions"].numpy().tobytes()
    ).hexdigest()
    control = load_parent(args.checkpoint).requires_grad_(True)
    start = time.monotonic()
    control_stats = update(
        control.model, continuation_optimizer(control.model, source), "v53", r, pv, args.seed, "cpu"
    )
    control_stats.update(
        update_seconds=time.monotonic() - start,
        collect_seconds=collect_seconds,
        replay_search_seconds=0.0,
        initial_actions=fingerprint,
        games=args.train_games,
    )
    student = load_parent(args.checkpoint).requires_grad_(True)
    start = time.monotonic()
    student_stats = train_distill(
        student, continuation_optimizer(student.model, source), records, args.seed
    )
    student_stats.update(
        update_seconds=time.monotonic() - start,
        collect_seconds=collect_seconds,
        replay_search_seconds=replay_seconds,
        initial_actions=fingerprint,
        games=args.train_games,
    )
    if control_stats["steps"] != student_stats["steps"] or control_stats["steps"] != 8:
        raise ValueError("The optimizer-step budgets diverged")
    for name, model, stats in (
        ("control", control, control_stats),
        ("student", student, student_stats),
    ):
        save_policy(model, args.out / f"{name}.pt", plan, f"C-{name}", stats)
    save_json(
        args.out / "training.json",
        dict(control=control_stats, student=student_stats, teacher=counts),
    )
    del control, student, source, r, pv, records
    # Reload the exact files that a local playing process would use.
    from offline.v5_teacher_arena import evaluate

    models = {
        name: load_live_rust_policy(args.out / f"{name}.pt", device="cpu", auto_expand_dex=False)
        for name in ("control", "student")
    }
    results = evaluate(
        parent, models, evaluation, pairs=args.eval_pairs, seed=plan["evaluate_seed"], budget=budget
    )
    if digest(args.checkpoint) != plan["checkpoint_sha256"]:
        raise ValueError("Input checkpoint changed during the pilot")
    save_json(
        args.out / "evaluation.json",
        dict(
            plan=plan,
            results=results,
            teacher_sha256=digest(args.out / "teacher.pt"),
            trajectory_sha256=digest(args.out / "trajectory.pt"),
            training_sha256=digest(args.out / "training.json"),
            policies={name: digest(args.out / f"{name}.pt") for name in models},
        ),
    )
    print(json.dumps({name: cell["score"] for name, cell in results["cells"].items()}), flush=True)


if __name__ == "__main__":
    main()
