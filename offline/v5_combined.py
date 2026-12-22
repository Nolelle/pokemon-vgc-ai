"""Public eight-row coverage plus selective search, with fully paired end results."""

import argparse
from contextlib import ExitStack
from functools import partial
from pathlib import Path
from unittest.mock import patch

import numpy as np

from offline import v5_adaptive as report, v5_scale as scale, v5_selective as sel
from selfplay.v5_teacher import save_json

OUT = Path("runs/v5_combined")
BASE = "10x4"
KEYS = [BASE, "10xfull", "10xblend", "10xdeep", "10xlong"]
MODES = {"10xfull": "reference", "10xblend": "blend3", "10xdeep": "depth3", "10xlong": "depth4"}
original = scale.decide


def decide(game, side, model, seed, raw, key, wide, force=False):
    if key == BASE:
        return original(game, side, model, seed, raw, key, wide, force)
    cache = getattr(game, "_combined", None)
    if cache is None:
        with patch.object(
            scale.teacher,
            "search_public_rust",
            partial(scale.rust_search.search_public_rust, min_prior_prob=0.0),
        ):
            choices, detail = sel.decisions(game, side, model, seed, raw)
        if not set(choices["blend3"]["mapped"]) <= set(choices["reference"]["mapped"]):
            raise ValueError("Shortlist expanded")
        game._combined = (seed, side, choices)
    saved_seed, saved_side, choices = game._combined
    if (seed, side) != (saved_seed, saved_side):
        raise ValueError("Cannot reuse decisions across positions")
    r = choices[MODES[key]]
    return dict(r, confidence=max(r["mapped"].values()), fallback=False)


def score(rows, arms, limit):
    # Each selective search already evaluated the unfiltered shallow action.
    adjusted = []
    for r in rows:
        records = r["searches"].copy()
        for k in arms:
            a = records[k]
            if k not in (BASE, "10xfull") and a["elapsed_seconds"] > limit:
                records[k] = dict(
                    records["10xfull"],
                    elapsed_seconds=min(limit, a["elapsed_seconds"])
                    if records["10xfull"]["elapsed_seconds"] <= limit
                    else a["elapsed_seconds"],
                )
        adjusted.append(dict(r, searches=records))
    return report.evaluate(adjusted, arms, limit)


def summarize(tags):
    rows = []
    for tag in tags:
        more, keys = report.load(tag)
        rows.extend(more)
    if len({r["game_seed"] for r in rows}) != len(rows):
        raise ValueError("Game overlap")
    data = {str(t): score(rows, keys, t) for t in [10, 11.6, 999]}
    data["counts"] = dict(
        positions=len(rows), branches=sum(len(r["terminal"]) * len(r["candidates"]) for r in rows)
    )
    data["late"] = {k: sum(r["searches"][k]["elapsed_seconds"] > 10 for r in rows) for k in keys}
    save_json(
        (OUT / tags[0] / "summary.json") if len(tags) == 1 else OUT / "confirmation.json", data
    )
    print(data["counts"], data["late"])
    for t in ("10", "999"):
        for k, v in data[t].items():
            print(
                t,
                k,
                round(v["score"] * 100, 3),
                v["changed"],
                np.round(np.array(v["diff"]["ci95"]) * 100, 3),
                round(v["seconds"], 2),
            )


def main():
    p = argparse.ArgumentParser()
    p.add_argument("tags", nargs="+")
    p.add_argument("--shard", type=int, default=0)
    p.add_argument("--verify", action="store_true")
    p.add_argument("--seed", type=int, default=81260000)
    a = p.parse_args()
    sources = scale.SOURCES + [Path(__file__), Path(report.__file__), Path(sel.__file__)]
    with ExitStack() as stack:
        for m in (scale, report):
            for attr, value in (("decide", decide), ("SOURCES", sources), ("OUT", OUT)):
                stack.enter_context(patch.object(m, attr, value))
        if a.verify:
            summarize(a.tags)
        else:
            tag = a.tags[0]
            scale.run(a.seed, a.shard, 4, 1 if tag == "pilot" else 48, KEYS, tag, 24)


if __name__ == "__main__":
    main()
