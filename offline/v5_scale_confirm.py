"""Independent confirmation including the frozen experimental value refinement."""

import argparse
from contextlib import ExitStack
import json
from pathlib import Path
from unittest.mock import patch

from offline import v5_adaptive as report, v5_scale as scale
from offline.v5_value_refine_adapter import load_refinement, refined_value

HEAD = Path("runs/v5_value_refine/full/frozen_head.json")
SELECTION = scale.OUT / "screen/selection.json"
EXTRA = [
    Path(__file__),
    Path(report.__file__),
    HEAD,
    SELECTION,
    Path("offline/v5_value_refine.py"),
    Path("offline/v5_value_refine_adapter.py"),
]


def main():
    p = argparse.ArgumentParser()
    p.add_argument("operation", choices=["run", "verify", "pilot"])
    p.add_argument("--shard", type=int, default=0)
    a = p.parse_args()
    head = load_refinement(HEAD)
    original = scale.decide

    def candidate(game, side, model, seed, raw, key, wide, force=False):
        if key.startswith("v"):
            with refined_value(model, head):
                return original(game, side, model, seed, raw, key[1:], wide, force)
        return original(game, side, model, seed, raw, key, wide, force)

    def check(row, key):
        if key.startswith("v"):
            alias = dict(row, searches={key[1:]: row["searches"][key]})
            original_check(alias, key[1:])
        else:
            original_check(row, key)

    original_check = report.check_record
    with ExitStack() as stack:
        for module in (report, scale):
            stack.enter_context(patch.object(module, "decide", candidate))
            stack.enter_context(
                patch.object(module, "SOURCES", scale.SOURCES + [x for x in EXTRA if x.exists()])
            )
        stack.enter_context(patch.object(report, "check_record", check))
        if a.operation == "pilot":
            scale.run(51010000, 0, 4, 1, ["10x4", "v10x4"], "valuepilot", 8)
        elif a.operation == "run":
            fixed, adaptive = json.loads(SELECTION.read_text())["policies"]
            arms = list(
                dict.fromkeys(["10x4", fixed, *adaptive.split("/")[:2], "v10x4", "v" + fixed])
            )
            scale.run(52260000, a.shard, 4, 48, arms, "confirm", 48)
        else:
            report.report("confirm")


if __name__ == "__main__":
    main()
