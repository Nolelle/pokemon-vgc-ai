"""Post-fit checks of coordination coverage and generalization. No model selection."""

import json
import torch
from offline.v54_experiment import ROOT, FIT, batch, center, identity, interval, load, predict
from offline.v54_policy import V54Policy


def main():
    torch.set_num_threads(1)
    model, _, data = load()
    frozen = torch.load(FIT, weights_only=True)
    if frozen["identity"] != identity():
        raise ValueError("Wrong fit")
    policy = V54Policy(model)
    result = {}
    for name, splits in [("train", ["train"]), ("dev", ["dev1", "dev2"])]:
        scores = []
        preds = []
        rows = []
        for split in splits:
            xs, y, r = batch(split, model, data["train" if split == "train" else "test"])
            scores.append(y)
            preds.append(predict(xs, frozen["states"])["joint"])
            rows.extend(r)
        y = torch.cat(scores)
        p = torch.cat(preds)
        obs = torch.cat(
            [
                torch.load(ROOT / f"{i}.pt", weights_only=True)["obs"]
                for i in sorted({r["batch"] for r in rows})
            ]
        )
        a = torch.tensor([r["actions"] for r in rows])
        _, choice = policy.choose(obs, a)
        torch.testing.assert_close(choice, p.argmax(1))
        value = y.mean(1)
        ids = torch.arange(len(rows))
        keys = [r["matchup"] for r in rows]
        # Align responses to the same second action when the ranking reversed.
        second = a[:, :, 1]
        same = (second[:, :2] == second[:, 2:]).all(1)
        flip = (second[:, :2] == second[:, 2:].flip(1)).all(1)
        ok = same | flip
        aligned = y.clone()
        aligned[flip, :, 2:] = y[flip, :, 2:].flip(2)
        grid = aligned[ok].reshape(-1, y.size(1), 2, 2)
        left, right = [part.mean(1) for part in grid.chunk(2, dim=1)]

        def interaction(x):
            return x[:, 0, 0] - x[:, 0, 1] - x[:, 1, 0] + x[:, 1, 1]

        def compare(x, z):
            additive = x.mean(1, keepdim=True) + x.mean(2, keepdim=True)

            def select(v):
                return z.flatten(1).gather(1, v.flatten(1).argmax(1, keepdim=True)).flatten()

            return select(x) - select(additive)

        k = [key for key, keep in zip(keys, ok, strict=True) if keep]
        gain = value[ids, choice] - value[:, 0]
        result[name] = dict(
            n=len(rows),
            equal_mse=float(center(value).square().mean()),
            joint_mse=float((center(value) - p).square().mean()),
            score_gain=float(gain.mean()),
            first_gain=float(gain[choice >= 2].mean()),
            second_only_gain=float(gain[choice == 1].mean()),
            identical_choice_sets=int(ok.sum()),
            interaction_product=interval(interaction(left) * interaction(right), k),
            exact_grid_vs_additive=interval((compare(left, right) + compare(right, left)) / 2, k),
            joint_vs_equal_on_rectangles=float(
                ((p[ok] - center(value[ok])).square() - center(value[ok]).square()).mean()
            ),
        )
    (ROOT / "diagnosis.json").write_text(json.dumps(result, indent=2))
    print(result)


if __name__ == "__main__":
    main()
