"""Repeat only the frozen value correction at the original 10 x 4 search budget."""

import argparse
from contextlib import ExitStack
from pathlib import Path
from unittest.mock import patch

from offline import v5_adaptive as report, v5_scale as scale
from offline.v5_scale_confirm import HEAD, EXTRA
from offline.v5_value_refine_adapter import load_refinement, refined_value

ARMS = ["10x4", "v10x4"]
PANELS = {"repeat1": 53260000, "repeat2": 54260000}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("panel", choices=[*PANELS, "verify"])
    parser.add_argument("--shard", type=int, default=0)
    args = parser.parse_args()
    head = load_refinement(HEAD)
    search = scale.decide
    validate = report.check_record
    sources = scale.SOURCES + EXTRA + [Path(__file__)]

    def decide(game, side, model, seed, raw, key, wide, force=False):
        if key == ARMS[1]:
            with refined_value(model, head):
                return search(game, side, model, seed, raw, ARMS[0], wide, force)
        return search(game, side, model, seed, raw, key, wide, force)

    def check(r, key):
        validate(dict(r, searches={ARMS[0]: r["searches"][key]}), ARMS[0])

    with ExitStack() as stack:
        for module in (scale, report):
            stack.enter_context(patch.object(module, "decide", decide))
            stack.enter_context(patch.object(module, "SOURCES", sources))
        stack.enter_context(patch.object(report, "check_record", check))
        if args.panel != "verify":
            scale.run(PANELS[args.panel], args.shard, 4, 48, ARMS, args.panel, 48)
            return
        seen = set()
        for tag in ["screen", "confirm"]:
            for file in (scale.OUT / tag).glob("*/roots.json"):
                import json

                seen.update(r["game_seed"] for r in json.loads(file.read_text())["rows"])
        rows = []
        summary = {}
        for name in PANELS:
            panel, arms = report.load(name)
            if arms != ARMS:
                raise ValueError("Wrong comparison")
            for r in panel:
                if r["game_seed"] in seen:
                    raise ValueError("Game reused")
                seen.add(r["game_seed"])
            rows.extend(panel)
            summary[name] = report.evaluate(panel, ARMS, 999)
        summary["complete"] = report.evaluate(rows, ARMS, 999)
        summary["10"] = report.evaluate(rows, ARMS, 10)
        summary["branches"] = sum(len(r["terminal"]) * len(r["candidates"]) for r in rows)
        scale.save_json(scale.OUT / "repeat.json", summary)
        print(summary["branches"], summary["complete"], summary["10"][ARMS[1]])


if __name__ == "__main__":
    main()
