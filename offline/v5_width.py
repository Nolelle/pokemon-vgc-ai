"""Isolated width comparisons, sharing the scale study's paired game machinery."""

import argparse
from contextlib import ExitStack
import inspect
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from offline import v5_scale as scale, v5_adaptive as report
from offline.v5_opening_study import choose_opening
from vgc.rl import replica_search, rust_search

OUT = Path("runs/v5_width")
KEYS = ["10x4", "12", "16", "24", "full8", "full16"]


def expand(fn, field, extra):
    src = inspect.getsource(fn)
    guard = f"1 <= {field} <= 8"
    if src.count(guard) != 1:
        raise ValueError("Search validation changed")
    scope = {**fn.__globals__, **extra}
    exec(compile(src.replace(guard, f"1 <= {field} <= 24"), "<offline-width>", "exec"), scope)
    return scope[fn.__name__]


def search(game, side, model, seed, raw, key, wide, force=False):
    width = 8 if key == "10x4" else int(key.removeprefix("full"))
    if width not in (8, 12, 16, 24):
        raise ValueError("Unknown width")
    measured = []
    solver = expand(replica_search.search_sampled_worlds, "max_actions", {})

    def solve(*args, **kwargs):
        result = solver(*args, **kwargs)
        measured.extend(len(a) for a in result.opponent_actions)
        return result

    fn = expand(rust_search.search_public_rust, "actions", dict(search_sampled_worlds=solve))
    if key.startswith("full"):
        fn = partial(fn, min_prior_prob=0.0)
    with patch.object(scale.teacher, "search_public_rust", fn):
        choice, audit = choose_opening(
            game, side, model, seed, scale.Budget(10, 4, actions=width), raw
        )
    if (
        audit["fallback"]
        or not measured
        or max(measured) > width
        or len(audit["candidate_actions"]) > width
    ):
        raise ValueError("Invalid width result")
    result = dict(choice=choice, confidence=max(audit["mapped"].values()), **audit)
    if force:
        check = scale_original(game, side, model, seed, raw, key, wide)
        if scale.untimed(check) != scale.untimed(result):
            raise ValueError("Width 8 failed parity")
    return dict(result, columns=measured)


scale_original = scale.decide
validate = report.check_record


def check(row, key):
    validate(dict(row, searches={"10x4": row["searches"][key]}), "10x4")


def summarize(tag):
    rows, keys = report.load(tag)
    data = {str(t): report.evaluate(rows, keys, t) for t in (10, 11.6, 15, 999)}
    data["counts"] = dict(
        n=len(rows), branches=sum(len(r["terminal"]) * len(r["candidates"]) for r in rows)
    )
    data["sizes"] = {}
    for k in keys:
        records = [r["searches"][k] for r in rows]
        data["sizes"][k] = dict(
            own=float(np.mean([len(a["candidate_actions"]) for a in records])),
            opponent=float(np.mean([np.mean(a["columns"]) for a in records])),
            new=sum(
                a["choice"] not in r["searches"]["10x4"]["mapped"]
                for a, r in zip(records, rows, strict=True)
            ),
        )
    scale.save_json(OUT / tag / "summary.json", data)
    print(data["counts"], data["sizes"])
    for t in ("10", "11.6", "999"):
        for k, v in data[t].items():
            print(
                t,
                k,
                round(v["score"] * 100, 3),
                v["changed"],
                v["stages"]["raw"],
                np.round(np.array(v["diff"]["ci95"]) * 100, 3),
                round(v["seconds"], 2),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tag")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--seed", type=int, default=61260000)
    p.add_argument("--arms", nargs="+", default=KEYS)
    a = p.parse_args()
    sources = scale.SOURCES + [Path(__file__), Path(report.__file__)]
    with ExitStack() as stack:
        for m in (scale, report):
            for attr, value in (("decide", search), ("SOURCES", sources), ("OUT", OUT)):
                stack.enter_context(patch.object(m, attr, value))
        stack.enter_context(patch.object(report, "check_record", check))
        if a.verify:
            summarize(a.tag)
        else:
            scale.run(a.seed, a.shard, 4, 1 if a.tag == "pilot" else 48, a.arms, a.tag, 24)


if __name__ == "__main__":
    main()
