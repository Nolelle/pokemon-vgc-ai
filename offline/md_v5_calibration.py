"""Compare outcome calibration on the 90 historical games with strict prefix checks."""

import argparse
import json
from collections import defaultdict
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pikapro.rl
import torch

from offline import audit_ladder_decisions as audit
from offline.evaluate_md_waves import CHAMP, digest
from vgc.rl import public_history
from vgc.rl.history_adapter import BASE_SIZE, HistoryAdapter
from vgc.rl.rust_policy import load_rust_policy


def decisions():
    args = SimpleNamespace(
        ladder_log=Path("runs/ladder.jsonl"), sessions=audit.SESSIONS, game=None, outcome="all"
    )
    with Path("runs/md_decisions.jsonl").open() as f:
        if json.loads(next(f))["checkpoint_sha256"] != digest(CHAMP):
            raise ValueError("Reference model changed")
        reference = {audit.decision_key(r): r for r in map(json.loads, f)}
    for game, _ in audit.select_games(args):
        b = audit.read_json(game["state_replay_path"])
        if (
            b["battle_tag"] != game["battle_tag"]
            or b["open_team_sheets"] != "reject"
            or b["player_side"] not in ("p1", "p2")
            or any(m[:2] in (["", "showteam"], ["", "split"]) for m in b["messages"])
        ):
            raise ValueError("Wrong replay or sheets visible")
        channel = pikapro.rl.ChannelSession(
            "championsvgc",
            observation="rich",
            masks="factored",
            team=b["own_packed_team"],
            username=b["player_username"],
        )
        h = public_history.PublicHistory()
        start = 0
        for n, d in enumerate(b["decisions"]):
            if d["phase"] != "move":
                continue
            end = d["observation_cutoff"]
            if end <= start or end > len(b["messages"]):
                raise ValueError("Invalid prefix")
            lines = ["|" + "|".join(row[1:]) for row in b["messages"][start:end] if len(row) > 1]
            channel.feed_many(lines)
            h.observe(lines)
            start = end
            ref = reference.pop((game["battle_tag"], n))
            if not channel.needs_action or ref["won"] != game["won"]:
                raise ValueError("Unmatched decision")
            yield dict(
                tag=b["battle_tag"],
                turn=d["turn"],
                won=int(game["won"]),
                expected=ref["raw"]["value"],
                obs=h.encode(channel.obs, int(b["player_side"] == "p2")),
            )
    if reference:
        raise ValueError("Incomplete replay")


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("folder", type=Path)
    args = p.parse_args()
    torch.set_num_threads(1)
    base = load_rust_policy(CHAMP)
    rows = list(decisions())
    obs = torch.from_numpy(np.stack([r.pop("obs") for r in rows]))
    enc = base.encode_board(obs[:, :BASE_SIZE])
    for name in ("champion", "control", "history"):
        view = enc
        if name != "champion":
            model = HistoryAdapter.load(
                args.folder / f"{name}.pt", digest(CHAMP), digest(Path(public_history.__file__))
            )
            view = model(base, enc, obs)
        vals = base.value_from_context(view.context)[0].numpy()
        if name == "champion":
            np.testing.assert_allclose(vals, [r["expected"] for r in rows], atol=0.0001)
        for v, r in zip(vals, rows, strict=True):
            r[name] = float((v + 1) / 2)
    grouped = defaultdict(list)
    for r in rows:
        grouped[r["tag"]].append(r)
    reports = {}
    for label, limit in (("all", 1000), ("opening", 3), ("first", 1)):
        metrics = np.stack(
            [
                np.mean(
                    [
                        [(r[k] - r["won"]) ** 2 for k in ("champion", "control", "history")]
                        for r in rs
                        if r["turn"] <= limit
                    ],
                    axis=0,
                )
                for rs in grouped.values()
            ]
        )
        reports[label] = dict(zip(("champion", "control", "history"), metrics.mean(0), strict=True))
    report = dict(games=len(grouped), decisions=len(rows), game_mean_brier=reports)
    (args.folder / "historical.json").write_text(
        json.dumps(dict(report=report, rows=rows), indent=2)
    )
    print(report)


if __name__ == "__main__":
    main()
