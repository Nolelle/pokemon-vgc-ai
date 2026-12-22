"""Cache only the reply rankings available at each earlier rated request."""

import argparse
import json
from pathlib import Path
from unittest.mock import patch
from offline import v5_reply_study as study, v5_full_game as base

OUT = Path("runs/v5_coverage")
SOURCES = ("ladder-v5-search-ab", "ladder-v5-ablation")


def rankings(worlds, components, **kwargs):
    data = []
    for w in worlds:
        if not w.used:
            continue
        root = w.root
        moves, species = study.search._extract_rust_request_meta(
            root.battle.request(root.opp_side_idx)
        )
        data.append(
            dict(
                fetched=list(w.fetched.items()),
                baseline=list(w.selected),
                weight=w.weight,
                moves=moves,
                species=species,
            )
        )
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("index", type=int, choices=(0, 1))
    args = parser.parse_args()
    base.readiness()
    base.torch.set_num_threads(1)
    assert base.digest(base.CHECKPOINT) == base.LADDER_SHA256
    model = base.load_parent(base.CHECKPOINT)
    folder = OUT / SOURCES[args.index]
    folder.mkdir(parents=True, exist_ok=True)
    log = Path("runs") / SOURCES[args.index] / "ladder.jsonl"
    with patch.object(study, "world_rows", rankings):
        for i, line in enumerate(log.read_text().splitlines()):
            game = json.loads(line)
            dest = folder / f"{i:03}.json"
            if dest.exists():
                if json.loads(dest.read_text())["tag"] != game["battle_tag"]:
                    raise ValueError("Game drift")
                continue
            bundle = json.loads(Path(game["state_replay_path"]).read_text())
            trace = json.loads(Path(game["trace_path"]).read_text())
            rows = study.replay_game(bundle, trace, model)
            if any(
                r["status"] != "ok" or not r["belief_hash_matches"] or not r["worlds"] for r in rows
            ):
                raise ValueError([r.get("reason") for r in rows])
            base.save_json(dest, dict(tag=game["battle_tag"], rows=rows))
            if i % 20 == 0:
                print(i, flush=True)


if __name__ == "__main__":
    main()
