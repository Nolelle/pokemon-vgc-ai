"""Isolate the effect of changing only our preview horizon on the 48 development teams."""

import json
import time
from pathlib import Path

import numpy as np
import torch

from offline.arena_md_search import load_expanded
from offline.arena_v5_direct import paired_games
from offline.evaluate_md_waves import CHAMP, digest
from vgc.battle_memory import BattleMemory
from vgc.rl.env import DirectBattle
from vgc.rl.replica_engine import ReplicaRustWorker
from vgc.rl.rust_policy import load_rust_policy
from vgc.rl.rust_search import search_teampreview_rust


def preview(worker, policy, teams, i):
    rng = np.random.default_rng(121301 + i)
    b = DirectBattle.start(worker, "opening", *teams, seed=rng.integers(1, 65536, size=4).tolist())
    try:
        game = worker._games["opening"].battle
        result = []
        for s, role in enumerate(("p1", "p2")):
            mem = BattleMemory("opening", our_role=role)
            mem.observe_protocol([line.split("|") for line in b.last_lines[role] if line])
            b.battles[role]._vgc_battle_memory = mem
            seed = int(rng.integers(2**31))
            for depth in (3, 5) if s == 0 else (3,):
                start = time.monotonic()
                wire, info = search_teampreview_rust(
                    b.battles[role],
                    teams[s],
                    policy,
                    game.encode_rich(s),
                    np.ones(game.space.preview_size, dtype=bool),
                    rollout_turns=depth,
                    seed=seed,
                )
                if any(info.get(k) for k in ("fallback", "budget_trimmed", "cancelled")):
                    raise ValueError(info)
                result.append(
                    dict(wire=wire.lstrip("/"), time_s=time.monotonic() - start, info=info)
                )
        return result
    finally:
        b.close()


def main():
    torch.set_num_threads(1)
    base = load_rust_policy(CHAMP)
    _, teams, ladder, manifest = load_expanded()
    out = Path("runs/roadmap_dec12/preview")
    out.mkdir(exist_ok=False)
    (out / "settings.json").write_text(
        json.dumps(
            dict(
                manifest=manifest,
                model=digest(CHAMP),
                source=digest(Path(__file__)),
                arena=digest(Path("offline/arena_v5_direct.py")),
            )
        )
    )
    changed = []
    pairs = []
    commands = []
    with ReplicaRustWorker() as worker, (out / "orders.jsonl").open("x") as log:
        for i, team in enumerate(teams):
            a, b, opp = preview(worker, base, [ladder, team], i)
            print(
                json.dumps(dict(opponent=i, original=a, deeper=b, opposing=opp)),
                file=log,
                flush=True,
            )
            if a["wire"] != b["wire"]:
                changed.append(i)
                pairs.append((len(teams), i))
                commands.extend([(a["wire"], opp["wire"]), (b["wire"], opp["wire"])])
    print("Changed previews", changed, flush=True)
    diffs = np.zeros((48, 64))
    with (out / "games.jsonl").open("x") as log:
        for rep in range(64):
            if not changed:
                break
            games = paired_games(
                base, [None, None], teams + [ladder], pairs, 122000 + rep, previews=commands
            )
            for i, g in zip(changed, games, strict=True):
                print(json.dumps(g), file=log)
                a, b = (0.5 if w is None else int(w == 0) for w in g["winners"])
                diffs[i, rep] = b - a
            log.flush()
    means = diffs.mean(1)
    half = 2.012 * means.std(ddof=1) / np.sqrt(len(means))
    report = dict(
        changed=changed,
        games=len(changed) * 128,
        difference=means.mean(),
        approx_ci95=[means.mean() - half, means.mean() + half],
        by_opponent=means.tolist(),
    )
    (out / "summary.json").write_text(json.dumps(report, indent=2))
    print(report)


if __name__ == "__main__":
    main()
