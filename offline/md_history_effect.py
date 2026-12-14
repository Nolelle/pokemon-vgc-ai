"""What evidence was available, and did the fitted policy use it? Offline diagnostics."""

import json
from collections import Counter
from pathlib import Path

import torch

from offline.evaluate_md_waves import CHAMP, digest
from offline.md_v5_calibration import decisions
from selfplay.train_v5_adapter import encode
from selfplay.v5_rollouts import ROOT
from vgc.rl import public_history as history
from vgc.rl.history_adapter import BASE_SIZE, HistoryAdapter
from vgc.rl.rust_policy import load_rust_policy


def events(x):
    h = x[:, BASE_SIZE:-1].reshape(-1, 12, history.HISTORY_MON_WIDTH)
    return {
        "prior_move": h[:, :, 0].ne(0).any(1),
        "opponent_prior_move": h[:, 6:, 0].ne(0).any(1),
        "negative_or_partial": h[:, :, history.OUTCOME_START + 1 : history.TARGET_START - 1]
        .ne(0)
        .any((1, 2)),
        "skipped": h[:, :, history.TARGET_START - 1].ne(0).any(1),
        "equal_priority_order": h[:, :, history.ORDER_START : history.ACTION_RANK]
        .ne(0)
        .any((1, 2)),
        "weather_elapsed": x[:, -1].ne(0),
        "any_history": x[:, BASE_SIZE:].ne(0).any(1),
    }


def counterfactual(x, name):
    y = x.clone()
    rows = y[:, BASE_SIZE:-1].reshape(-1, 12, history.HISTORY_MON_WIDTH)
    if name == "all":
        y[:, BASE_SIZE:] = 0
    elif name == "order":
        rows[:, :, history.ORDER_START :] = 0
    elif name == "action":
        rows[:, :, : history.OUTCOME_START] = 0
    elif name == "result_target":
        rows[:, :, history.OUTCOME_START : history.ORDER_START] = 0
    elif name == "weather":
        y[:, -1] = 0
    else:
        raise ValueError(name)
    return y


def probabilities(base, view, actions, masks):
    logits = torch.stack([base.slot0_logits(view), base.slot1_logits(view, actions[:, 0])], dim=1)
    return logits.masked_fill(~masks, -torch.inf).softmax(-1)


@torch.no_grad()
def effect(model, base, batch):
    x = batch["obs"]
    enc = base.encode_board(x[:, :BASE_SIZE])
    view = model(base, enc, x)
    refs = probabilities(base, view, batch["actions"], batch["masks"])
    pred = base.value_from_context(view.context)[0]
    out = {}
    for name in ("all", "order", "action", "result_target", "weather"):
        masked = model(base, enc, counterfactual(x, name))
        p = probabilities(base, masked, batch["actions"], batch["masks"])
        delta = (p - refs).abs().sum(-1) / 2
        dval = (base.value_from_context(masked.context)[0] - pred).abs() / 2
        out[name] = torch.stack(
            (
                delta.mean(1),
                delta.max(1).values,
                (refs.argmax(2) != p.argmax(2)).any(1).float(),
                dval,
            ),
            dim=1,
        )
    return out


def main():
    torch.set_num_threads(1)
    base = load_rust_policy(CHAMP).requires_grad_(False)
    models = {
        n: HistoryAdapter.load(
            ROOT.parent / f"v5_{n}/history.pt", digest(CHAMP), digest(Path(history.__file__))
        )
        for n in (128, 512)
    }
    info = json.loads((ROOT / "rollouts.json").read_text())
    counts = {}
    results = {n: {} for n in models}
    for group in ("train", "test", "ladder"):
        if group == "ladder":
            batches = [dict(obs=torch.stack([torch.from_numpy(row["obs"]) for row in decisions()]))]
        else:
            batches = encode(ROOT / f"{group}_{i:04}.npz" for i in range(info[group]))
        totals = Counter()
        for batch in batches:
            x = batch["obs"]
            totals["decisions"] += len(x)
            totals.update({k: int(v.sum()) for k, v in events(x).items()})
            if group == "test":
                for idx in torch.arange(len(x)).split(256):
                    for n, model in models.items():
                        for k, t in effect(
                            model, base, {k: v[idx] for k, v in batch.items()}
                        ).items():
                            results[n].setdefault(k, []).append(t)
        counts[group] = dict(totals)
    for groups in results.values():
        for key, blocks in list(groups.items()):
            m = torch.cat(blocks)
            groups[key] = dict(
                mean_slot_tv=float(m[:, 0].mean()),
                p95_max_slot_tv=float(m[:, 1].quantile(0.95)),
                changed_any_slot_argmax=int(m[:, 2].sum()),
                mean_abs_win_change=float(m[:, 3].mean()),
            )
    out = dict(frequency=counts, ablation=results)
    print(json.dumps(out, indent=2))
    (ROOT.parent / "history_effect.json").write_text(json.dumps(out, indent=2))


if __name__ == "__main__":
    main()
