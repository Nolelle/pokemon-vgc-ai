"""One-batch training interventions. Same starting policy, rows, targets and update order."""

import json
import torch
from offline.v5_mechanism import OUT, change, predictions
from selfplay.train_v5_campaign import make, readiness, SEED
from selfplay.train_v53 import update
from selfplay.train_v5_history_rate import CONTROL, optimizer
from selfplay.v53_rollout import collect

RATES = {
    "full": 5e-4,
    "without_aux": 5e-4,
    "lower": 5e-5,
    "one_copy": 5e-4,
    "no_moves": 5e-4,
    "scaled": 5e-4,
    "off": 5e-4,
}


def inputs(x, mode):
    if mode in ("off", "no_moves"):
        return change(x, mode)
    if mode == "one_copy":
        # Preserve both move identities when different. Drop the eligible copy
        # only when both fields encode exactly the same action.
        y = x.clone()
        h = y[:, 1208:1424].view(-1, 12, 18)
        h[:, :, 0].masked_fill_(h[:, :, 0] == h[:, :, 1], 0)
        return y
    return x


def scaled_input(width):
    def scale(_module, args):
        x = args[0]
        return (torch.cat([x[..., : 2 * width] * 0.1, x[..., 2 * width :]], -1),)

    return scale


def main():
    torch.set_num_threads(1)
    readiness()
    pool = json.loads((CONTROL / "meta.json").read_text())["train"]
    records = []
    for seed in [SEED, 12554001, 12554002]:
        init = make("v5", "cpu")
        r, pv = collect(init, pool, 256, seed, "cpu")
        with torch.no_grad():
            p, _ = predictions(init, r["obs"][:768], {k: t[:768] for k, t in r.items()})
        for mode, rate in RATES.items():
            m = make("v5", "cpu")
            opt = optimizer(m)
            opt.param_groups[-1]["lr"] = rate
            if mode == "scaled":
                m.history_proj.register_forward_pre_hook(scaled_input(m.base.width))
            data = dict(r, obs=inputs(r["obs"], mode))
            # All variants must agree on old action probabilities at zero initialization.
            sample = {k: t[:768] for k, t in data.items()}
            with torch.no_grad():
                torch.testing.assert_close(predictions(m, sample["obs"], sample)[0], p)
            stats = update(m, opt, "v4" if mode == "without_aux" else "v53", data, pv, seed, "cpu")
            with torch.no_grad():
                q, _ = predictions(m, sample["obs"], sample)
            record = dict(
                seed=seed,
                mode=mode,
                rate=rate,
                kl=stats["kl"],
                moved=float((p - q).abs().sum(-1).mean() / 2),
            )
            print(record, flush=True)
            records.append(record)
    (OUT / "projection.json").write_text(json.dumps(records, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
