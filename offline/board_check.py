"""Which guess about the opponent makes search's boards too easy? Marks: docs/forecast_check.md.

At each position of the forecast check, the guessed boards are rebuilt with the opponent's real
details swapped in one kind at a time, and finished the same way. Offline scoring only: real
details never reach a choice made by the bot.

python -m offline.board_check [--positions 1000] [--pool sheets]
"""

from __future__ import annotations

import argparse
import dataclasses
import json
from multiprocessing import get_context
from pathlib import Path
import traceback

import numpy as np
import torch

from offline import diag_branches as branch
from offline import forecast_check as fc
from offline import v5_coverage_pool as pool
from offline.diag_spreads import STAT_IDS, parse_member
from offline.mirror_eval import interval
from selfplay.train_v5_campaign import readiness
from selfplay.v5_teacher import save_json
from vgc.models import PolicyConfig
from vgc.rl.live_mirror import _base_species_id, load_species, set_priors_for

KINDS = ("stats", "moves", "items", "brought")
SPLIT = {
    "real held items": ("held",),
    "real abilities": ("ability",),
    "usual abilities": ("usual",),
    "all but held items": ("stats", "moves", "ability", "brought"),
    "all but abilities": ("stats", "moves", "held", "brought"),
    "usual abilities, rest real": ("stats", "moves", "held", "usual", "brought"),
}
OUT = Path("runs/forecast_check/boards")


def real_details(team, order):
    """The opponent's true sets, stats and brought four, keyed as the mirror expects."""
    sets, stats, names = {}, {}, []
    for member in team.split("]"):
        f, guess = parse_member(member)
        key = _base_species_id(pool.member_species(member))
        names.append(key)
        sets[key] = dict(
            moves=[pool.to_id(m) for m in f[4].split(",")],
            item=pool.to_id(f[2]) or None,
            ability=pool.to_id(f[3]) or None,
        )
        stats[key] = ({s: int(guess.sp.get(s, 0)) for s in STAT_IDS}, guess.nature)
    digits = [int(c) - 1 for c in order if c.isdigit()][:4]
    return sets, stats, tuple(names[i] for i in digits)


def usual_ability(species):
    """The legal ability seen most in public games. Public information only."""
    seen = (set_priors_for(PolicyConfig())["species"].get(species) or {}).get("abilities") or {}
    legal = {pool.to_id(a) for a in load_species()[species]["abilities"].values()}
    return max((a for a in seen if a in legal), key=lambda a: (seen[a], a), default=None)


def swapped(h, kinds, real):
    """Hypothesis h with the real details of the given kinds."""
    sets, stats, brought = real
    mixed = {}
    for key, true in sets.items():
        now = dict((h.sets or {}).get(key) or {})
        if "moves" in kinds:
            now["moves"] = true["moves"]
        if "items" in kinds:
            now.update(item=true["item"], ability=true["ability"])
        if "held" in kinds:
            now["item"] = true["item"]
        if "ability" in kinds:
            now["ability"] = true["ability"]
        if "usual" in kinds and not now.get("ability"):
            now["ability"] = usual_ability(key)
        mixed[key] = now
    return dataclasses.replace(
        h,
        sets=mixed,
        spreads=stats if "stats" in kinds else h.spreads,
        brought=brought if "brought" in kinds else h.brought,
    )


def arms():
    if fc._STATE.get("split"):
        return {"guess": (), **SPLIT, "all real": KINDS}
    out = {"guess": ()}
    out.update({f"real {k}": (k,) for k in KINDS})
    out.update({f"all but {k}": tuple(x for x in KINDS if x != k) for k in KINDS})
    out["all real"] = KINDS
    return out


def _init(pool_name, split):
    fc._init(pool_name)
    fc._STATE["split"] = split


@torch.no_grad()
def position(index):
    try:
        model, teams = fc._STATE["model"], fc._STATE["teams"]
        at = fc.reach(index, model, teams)
        if at is None:
            return dict(index=index, error="no game reached the turn")
        game, side, pair = at["game"], at["side"], at["pair"]
        try:
            foe = 1 - side
            view, memory = game.db.battles[f"p{side + 1}"], game.memory[side]
            real = real_details(teams[pair[foe]], at["orders"][foe])
            base = game.mirror[side].hypotheses(view, memory=memory, worlds=10)
            out, seed = {}, fc.SEED + index + 10**7
            for name, kinds in arms().items():
                rows = [
                    (
                        game.mirror[side].build(
                            view, swapped(h, kinds, real) if kinds else h, memory=memory
                        ),
                        float(h.weight),
                    )
                    for h in base
                ]
                out[name] = branch.finish(rows, model, model, fc.FINISHES, seed).mean()
            root = rows[0][0]  # all real: both seats should now see what they really see
            unlike = {
                who: np.flatnonzero(
                    ~np.isclose(root.encode_obs(root.battle, s), game.observation(s)[0], atol=1e-4)
                ).tolist()
                for who, s in (("us", side), ("them", foe))
            }
            truth = fc.truth(game.battle, side, model, fc.SEED + index + 2 * 10**7).mean()
            return dict(
                index=index,
                turn=at["turn"],
                teams=[int(pair[side]), int(pair[foe])],
                truth=float(truth),
                score={k: float(v) for k, v in out.items()},
                unlike=unlike,
            )
        finally:
            game.close()
    except Exception:
        return dict(index=index, error=traceback.format_exc())


def split_report(rows):
    teams, turn = (np.array([r[k] for r in rows]) for k in ("teams", "turn"))
    truth = np.array([r["truth"] for r in rows])
    x = {k: np.array([r["score"][k] for r in rows]) for k in rows[0]["score"]}
    out = {}
    for name, use in (("all", turn > 0), ("early", turn <= 2), ("late", turn > 2)):
        out[name] = dict(
            too_easy={k: interval((v - truth)[use], teams[use]) for k, v in x.items()},
            removed={
                k: interval((x["guess"] - x[k])[use], teams[use])
                for k in ("real held items", "real abilities", "usual abilities")
            },
            left={
                k: interval((x[k] - x["all real"])[use], teams[use])
                for k in ("all but held items", "all but abilities", "usual abilities, rest real")
            },
        )
    return out


def report(rows):
    teams = np.array([r["teams"] for r in rows])
    turn = np.array([r["turn"] for r in rows])
    truth = np.array([r["truth"] for r in rows])
    x = {k: np.array([r["score"][k] for r in rows]) for k in rows[0]["score"]}

    def table(use):
        g = teams[use]
        return dict(
            positions=int(use.sum()),
            too_easy={k: interval((v - truth)[use], g) for k, v in x.items()},
            removed_alone={k: interval((x["guess"] - x[f"real {k}"])[use], g) for k in KINDS},
            left_if_not_fixed={
                k: interval((x[f"all but {k}"] - x["all real"])[use], g) for k in KINDS
            },
        )

    return dict(
        all=table(turn > 0),
        early=table(turn <= 2),
        late=table(turn > 2),
        boards_unlike_real={
            who: float(np.mean([bool(r["unlike"][who]) for r in rows])) for who in ("us", "them")
        },
    )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--positions", type=int, default=1000)
    p.add_argument("--pool", choices=("ladder", "sheets"), default="ladder")
    p.add_argument("--split", action="store_true", help="separate held items from abilities")
    p.add_argument("--out", type=Path, default=OUT)
    a = p.parse_args()
    readiness()
    a.out.mkdir(parents=True, exist_ok=True)
    stem = a.pool + ("_split" if a.split else "")
    path = a.out / f"{stem}.jsonl"
    done = [json.loads(x) for x in path.read_text().splitlines()] if path.exists() else []
    left = sorted(set(range(a.positions)) - {r["index"] for r in done})
    with get_context("spawn").Pool(4, _init, (a.pool, a.split)) as workers, path.open("a") as f:
        for r in workers.imap_unordered(position, left):
            done.append(r)
            f.write(json.dumps(r) + "\n")
            f.flush()
    bad = [r for r in done if "error" in r]
    rows = sorted((r for r in done if "error" not in r), key=lambda r: r["index"])
    out = dict(
        failed=len(bad),
        reasons=[r["error"][-300:] for r in bad[:3]],
        **(split_report if a.split else report)(rows),
    )
    save_json(a.out / f"{stem}.json", out)
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
