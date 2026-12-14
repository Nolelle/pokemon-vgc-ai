"""Check whole greedy choices, including changes hidden by a recorded first slot."""

import json
import numpy as np
import torch
from offline.v53_audit import (
    ROOT,
    Champion,
    EraseOrder,
    build,
    collect,
    digest,
    outcomes,
    pair,
    pools,
    readiness,
    replay,
    restore,
    spec,
    summarize,
    V5_OBS_SIZE,
)


@torch.no_grad()
def main():
    torch.set_num_threads(1)
    readiness()
    data = pools()
    champ = build("v4", "cpu")[0]
    path = ROOT / "v53/policy_100000.pt"
    model, _, _ = restore(path, "v53", spec(data, "mps"), "cpu")
    for seed in [12185000, 12185001]:
        folder = ROOT / f"audit_{seed}"
        plan = json.loads((folder / "plan.json").read_text())
        assert digest(path) == plan["checkpoint"]
        old = {a["row"]: i for i, a in enumerate(plan["rows"])}
        r, pv = collect(champ, data["test"], 256, seed, "cpu")
        obs = r["obs"]
        picks = []
        for player in (model, EraseOrder(model)):
            e = player.encode_board(obs)
            first = player.slot0_logits(e).masked_fill(~r["masks"][:, 0], -torch.inf).argmax(1)
            picks.append((first, player.slot1_logits(e, first)))
        ids = obs[:, V5_OBS_SIZE:].ne(0).any(1).nonzero().flatten().tolist()
        roots = replay(data["test"], seed, r, pv, set(ids))
        rows, cases, reuse = [], [], {}
        for i in ids:
            game, s, reply = roots[i]
            a, b = [pair(game, s, int(first[i]), scores[i]) for first, scores in picks]
            if i in old:
                prior = plan["rows"][old[i]]
                assert (prior["greedy_full"], prior["greedy_erased"], prior["reply"]) == (
                    a,
                    b,
                    reply,
                )
            if a == b:
                continue
            if i in old and (prior["full"], prior["erased"]) == (a, b):
                reuse[len(rows)] = old[i]
            else:
                cases.append((game, s, a, b, reply))
            rows.append(
                dict(
                    row=i,
                    game=int(r["game"][i]),
                    slot="first" if picks[0][0][i] != picks[1][0][i] else "second",
                    prior=bool(obs[i, V5_OBS_SIZE:].reshape(2, 2, 3, 2)[:, :, 0].ne(0).any()),
                    greedy_same=False,
                    full=a,
                    erased=b,
                    reply=reply,
                    side=s,
                    turn=game.turn,
                )
            )
        print(seed, len(rows), len(cases), flush=True)
        report = dict(
            rows=rows, extra=[j for j in range(len(rows)) if j not in reuse], reused=reuse
        )
        for name in ["sampled", "recorded"]:
            original = np.load(folder / f"{name}.npy")
            group = cases if name == "recorded" else [(g, s, a, b, None) for g, s, a, b, _ in cases]
            extra = iter(outcomes(Champion(champ), group, 32, seed + 4000))
            scores = np.stack(
                [original[reuse[j]] if j in reuse else next(extra) for j in range(len(rows))]
            )
            np.save(folder / f"greedy_{name}.npy", scores)
            report[name] = summarize(rows, scores)
            print(name, report[name]["all"], flush=True)
        (folder / "greedy.json").write_text(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
