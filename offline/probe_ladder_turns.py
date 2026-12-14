#!/usr/bin/env python
"""Re-run live rust-search at chosen turns of a recorded ladder game, per checkpoint.

Rebuilds the exact player view from the state-replay bundle, and at each requested
turn runs ``search_public_rust`` (ladder defaults) with every checkpoint given. Prints
our search distribution and the world-0 opponent columns (with move names from that
world's hypothesised request) so you can see whether e.g. an Encore line is modelled.

    .venv/bin/python offline/probe_ladder_turns.py --session 20261210T003620Z --game 21 \
      --turns 2 7 --checkpoints runs/a.pt runs/b.pt
"""

from __future__ import annotations

import argparse
import asyncio
import json
import re
import sys
from dataclasses import replace
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))

from vgc.battle_state_replay import _feed_messages, _replay_player  # noqa: E402
from vgc.models import PolicyConfig  # noqa: E402
from vgc.rl.rust_policy import load_rust_policy  # noqa: E402
from vgc.rl.rust_search import (  # noqa: E402
    RustExactMirror,
    _extract_rust_request_meta,
    search_public_rust,
)


def _label(action: str, moves: list[list[str]]) -> str:
    def one(part: str, slot: int) -> str:
        m = re.match(r"\s*move (\d+)(.*)", part)
        if m and slot < len(moves) and int(m.group(1)) - 1 < len(moves[slot]):
            return f"{moves[slot][int(m.group(1)) - 1]}{m.group(2)}"
        return part.strip()

    parts = action.split(",")
    return " / ".join(one(p, i) for i, p in enumerate(parts))


def main() -> int:
    p = argparse.ArgumentParser()
    p.add_argument("--session", required=True)
    p.add_argument("--game", type=int, required=True, help="1-based game number in session")
    p.add_argument("--turns", type=int, nargs="+", required=True)
    p.add_argument("--checkpoints", type=Path, nargs="+", required=True)
    p.add_argument("--device", default="mps")
    p.add_argument("--repeats", type=int, default=3, help="search seeds per turn")
    args = p.parse_args()

    rows = [json.loads(x) for x in (REPO / "runs/ladder.jsonl").read_text().splitlines() if x.strip()]
    rows = [r for r in rows if r.get("session_id") == args.session]
    row = rows[args.game - 1]
    print(f"game {args.game}: vs {row['opponent']} ({row.get('opponent_rating')}) lost={row['lost']}")
    path = Path(row["state_replay_path"])
    bundle = json.loads(path.read_text())
    team = bundle["own_packed_team"]
    policies = {c.parent.name + "/" + c.name: load_rust_policy(c, args.device) for c in args.checkpoints}
    player, tag = _replay_player(bundle)
    player.config = replace(player.config, clock_guard_enabled=False)
    out: list[dict] = []

    def decide(battle):
        turn = int(getattr(battle, "turn", 0) or 0)
        if turn in args.turns and not any(o["turn"] == turn for o in out):
            memory = getattr(battle, "_vgc_battle_memory", None)
            own = [m.species for m in battle.active_pokemon if m]
            foe = [m.species for m in battle.opponent_active_pokemon if m]
            print(f"\n=== turn {turn}: ours {own} vs foe {foe}")
            for name, pol in policies.items():
                for rep in range(args.repeats):
                    mirror = RustExactMirror(team, PolicyConfig(exact_search_total_hypotheses=10))
                    try:
                        res, audit = search_public_rust(
                            battle, team, pol, worlds=10, actions=8, seeds=4, iterations=2000,
                            seed=1000 + rep, mirror=mirror, memory=memory, second_turn_branch=1,
                        )
                        hyps = mirror.hypotheses(battle, memory=memory, worlds=10)
                        per_world_moves = []
                        for h in hyps:
                            r = mirror.build(battle, h, memory=memory)
                            per_world_moves.append(
                                _extract_rust_request_meta(r.battle.request(1 - r.our_side_idx))[0]
                            )
                        opp_moves = per_world_moves[0]
                        enc_worlds = [
                            wi for wi, mv in enumerate(per_world_moves)
                            if any("encore" in m for slot in mv for m in slot)
                        ]
                        enc_mass = []
                        for wi in enc_worlds:
                            if wi < len(res.opponent_actions):
                                enc_mass.append(sum(
                                    pr for a, pr in zip(res.opponent_actions[wi], res.opponent_probabilities[wi])
                                    if "encore" in _label(a, per_world_moves[wi])
                                ))
                        print(f"    worlds with Encore in the hypothesised set: {len(enc_worlds)}/{len(hyps)}; "
                              f"Encore mass in those worlds' columns: {[round(x, 3) for x in enc_mass]}")
                        our_moves = audit.get("root_slot_moves") or []
                    finally:
                        mirror.close()
                    ours = sorted(zip(res.actions, res.probabilities), key=lambda t: -t[1])[:4]
                    opp = sorted(zip(res.opponent_actions[0], res.opponent_probabilities[0]), key=lambda t: -t[1])
                    print(f"  [{name} seed{rep}] value={res.value:+.3f}")
                    print("    ours: " + "; ".join(f"{_label(a, our_moves)} {pr:.0%}" for a, pr in ours))
                    print("    opp w0 cols: " + "; ".join(f"{_label(a, opp_moves)} {pr:.0%}" for a, pr in opp))
                    out.append({"turn": turn, "ckpt": name, "rep": rep, "ours": ours,
                                "opp": [(_label(a, opp_moves), pr) for a, pr in opp]})
        return player.choose_random_move(battle)

    player.decide = decide
    asyncio.run(_feed_messages(player, tag, [[str(x) for x in m] for m in bundle["messages"]]))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
