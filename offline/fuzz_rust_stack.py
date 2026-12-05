#!/usr/bin/env python
"""Fuzz the live `rust-search` ladder stack against the real Showdown engine.

Each battle pairs two teams (random Reg M-C-legal teams from
`tools/fuzz_random_teams.mjs`, mixed with `teams/mc_ladder_*`) inside a Showdown
`SimWorker` (ground truth, exactly the protocol a ladder client receives). Each seat is
the REAL `RustLadderPlayer` built by `ladder/run_ladder.py::_make_session_player`
(random-init `policy_version=4` checkpoint, so its moves are diverse rather than good),
fed raw lines + memory the same way `VgcPlayer._handle_battle_message` does, and asked
to `decide()`/`decide_teampreview()` directly -- i.e. WITHOUT the exception-safe
fallback, so every exception is visible. Search mode, widths and usernames are
randomized per battle. A seat is sometimes a random legal mover to reach odd states.

Bugs recorded (grouped, with examples):

* any exception from preview/turn search, or a fallback to neural preview
* an order Showdown rejects (`InvalidChoice`)
* a search result with no actions, non-finite / unnormalized probabilities, or a value
  outside [-1, 1]
* a search action that cannot be matched to any order in the Showdown request

Usage:
    .venv/bin/python offline/fuzz_rust_stack.py --battles 40 --workers 4 --seed 1
"""

from __future__ import annotations

import argparse
import json
import math
import multiprocessing as mp
import random
import subprocess
import tempfile
import time
import traceback
from collections import Counter
from pathlib import Path
from typing import Any

from vgc.config import REPO_ROOT, SHOWDOWN_REPO

LADDER_TEAMS = sorted((REPO_ROOT / "teams").glob("mc_ladder_*.packed.txt"))
USERNAMES = ("p1", "p2", "Fuzz Bot A", "laplaceTheorems", "x y-z.", "Ally Two")


def random_teams(count: int, seed: int) -> list[str]:
    out = subprocess.run(
        ["node", str(REPO_ROOT / "tools" / "fuzz_random_teams.mjs"), str(SHOWDOWN_REPO), str(count), str(seed)],
        check=True,
        capture_output=True,
        text=True,
    )
    return json.loads(out.stdout)


def _make_policy_checkpoint(path: Path) -> Path:
    import torch

    from vgc.rl.rust_policy import RustFactoredPolicy, save_rust_policy

    torch.manual_seed(0)
    policy = RustFactoredPolicy(width=32, layers=1, policy_version=4).eval()
    return save_rust_policy(path, policy)


def _make_player(ckpt: Path, team: str, username: str, rng: random.Random, tmp: Path):
    import sys

    sys.path.insert(0, str(REPO_ROOT / "ladder"))
    from run_ladder import _make_session_player  # type: ignore

    from vgc.config import FORMAT_ID
    from vgc.models import PolicyConfig

    mode = rng.choice(("matrix", "matrix", "matrix", "mcts", "hybrid"))
    kwargs = dict(
        replica_worlds=rng.choice((2, 4, 6, 10)),
        replica_actions=rng.choice((3, 4, 8)),
        replica_seeds=rng.choice((1, 2, 4)),
        replica_iterations=rng.choice((100, 400)),
        replica_seed=rng.randint(1, 10**6),
        rust_preview_search=rng.random() < 0.8,
        rust_turn2_branch=rng.choice((1, 1, 2)),
        rust_search_mode=mode,
        rust_mcts_simulations=rng.choice((16, 32)),
    )
    player = _make_session_player(
        checkpoint_path=ckpt,
        device="cpu",
        policy_mode="rust-search",
        artifacts_dir=tmp / f"art-{username}-{rng.random()}",
        log_path=tmp / "ladder.jsonl",
        session_id="fuzz",
        config=PolicyConfig(),
        team=team,
        battle_format=FORMAT_ID,
        accept_open_team_sheet=False,
        start_listening=False,
        account_configuration=None,
        **kwargs,
    )
    player._fuzz_desc = f"{mode} w{kwargs['replica_worlds']} a{kwargs['replica_actions']} s{kwargs['replica_seeds']}"
    return player


def _check_result(result: Any, audit: dict, record) -> None:
    probs = list(result.probabilities)
    if not result.actions:
        record("search_empty_actions", "")
    if len(probs) != len(result.actions):
        record("search_probs_len", f"{len(probs)} vs {len(result.actions)}")
    if any(not math.isfinite(p) or p < -1e-9 for p in probs) or abs(sum(probs) - 1.0) > 1e-4:
        record("search_bad_probs", f"{probs}")
    if not math.isfinite(result.value) or not -1.0 - 1e-6 <= result.value <= 1.0 + 1e-6:
        record("search_bad_value", f"{result.value}")


def run_battle(args: tuple[int, str, str, int, str]) -> dict[str, Any]:
    bi, t1, t2, seed, ckpt = args
    import torch

    torch.set_num_threads(1)

    from vgc.actions import enumerate_joint_orders, index_locked_choice, index_switch_choice
    from vgc.rl.env import DirectBattle, InvalidChoice, SimWorker, choice_string
    from vgc.rl.rust_search import match_pikapro_choice_to_order

    rng = random.Random(seed)
    bugs: Counter[str] = Counter()
    examples: dict[str, list[str]] = {}
    stats: Counter[str] = Counter()
    battles_hit: dict[str, set[int]] = {}

    def record(group: str, detail: str) -> None:
        bugs[group] += 1
        ex = examples.setdefault(group, [])
        if len(ex) < 3:
            ex.append(f"b{bi} seed={seed} {detail}"[:60000])
        battles_hit.setdefault(group, set()).add(bi)

    names = rng.sample(USERNAMES, 2)
    usernames = {"p1": names[0], "p2": names[1]}
    teams = {"p1": t1, "p2": t2}
    tag = f"fuzz-{bi}"
    with tempfile.TemporaryDirectory() as tmpd, SimWorker(SHOWDOWN_REPO) as worker:
        tmp = Path(tmpd)
        players: dict[str, Any] = {}
        for side in ("p1", "p2"):
            if rng.random() < 0.8:
                players[side] = _make_player(Path(ckpt), teams[side], usernames[side], rng, tmp)
            else:
                players[side] = None  # random legal mover

        db = DirectBattle.start(
            worker, tag, t1, t2, seed=[rng.randint(1, 60000) for _ in range(4)], usernames=usernames
        )

        transcript: dict[str, list[str]] = {"p1": [], "p2": []}

        def feed(lines_by_side: dict[str, list[str]]) -> None:
            for side in ("p1", "p2"):
                transcript[side].extend(lines_by_side.get(side) or [])
            for side, player in players.items():
                if player is None:
                    continue
                for line in lines_by_side.get(side) or []:
                    msg = line.split("|")
                    if len(msg) < 2:
                        continue
                    player._memory_for_tag(tag).observe_protocol([msg])
                    player._observe_raw_protocol_line(tag, msg)

        feed(db.last_lines)
        steps = 0
        try:
            while not db.ended and steps < 80:
                steps += 1
                choices: dict[str, str] = {}
                for side in db.sides_to_move():
                    battle = db.battles[side]
                    player = players[side]
                    ctx = f"{side}({usernames[side]}) t={battle.turn} {getattr(player, '_fuzz_desc', 'random')}"
                    if battle.teampreview:
                        if player is None:
                            order = list(range(1, 7))
                            rng.shuffle(order)
                            choices[side] = "team " + "".join(map(str, order[:4]))
                            continue
                        stats["preview_decisions"] += 1
                        import logging

                        warned: list[str] = []

                        class _Catch(logging.Handler):
                            def emit(self, rec):  # noqa: D401
                                if "preview search failed" in rec.getMessage():
                                    warned.append(
                                        "".join(traceback.format_exception(*rec.exc_info))
                                        if rec.exc_info
                                        else rec.getMessage()
                                    )

                        h = _Catch()
                        player.logger.addHandler(h)
                        try:
                            cmd = player.decide_teampreview(battle)
                        except Exception:
                            record("preview_exception", f"{ctx}\n{traceback.format_exc()}")
                            cmd = "/team 1234"
                        finally:
                            player.logger.removeHandler(h)
                        for w in warned:
                            record("preview_search_fallback", f"{ctx}\n{w}")
                        digits = cmd.replace("/team", "").strip()
                        if len(digits) != 4 or len(set(digits)) != 4 or not set(digits) <= set("123456"):
                            record("preview_bad_order", f"{ctx} {cmd!r}")
                            digits = "1234"
                        choices[side] = "team " + digits
                        continue
                    legal = enumerate_joint_orders(battle)
                    if not legal:
                        record("no_legal_orders", ctx)
                        continue
                    if player is None:
                        order = rng.choice(legal)
                    else:
                        stats["turn_decisions"] += 1
                        t0 = time.perf_counter()
                        try:
                            order = _decide_checked(
                                player, battle, legal, record, ctx, match_pikapro_choice_to_order,
                                transcript[side][-400:],
                            )
                        except Exception:
                            record("turn_exception", f"{ctx}\n{traceback.format_exc()}")
                            order = rng.choice(legal)
                        stats["turn_ms"] += int(1000 * (time.perf_counter() - t0))
                    msg = order.message if hasattr(order, "message") else str(order)
                    msg = index_switch_choice(battle, index_locked_choice(battle, msg))
                    choices[side] = choice_string(msg.replace("/choose ", "", 1))
                if not choices:
                    break
                try:
                    res = db.step(choices)
                except InvalidChoice as exc:
                    record("invalid_choice", f"choices={choices} {exc}")
                    break
                feed(res.lines)
        except Exception:
            record("harness_exception", traceback.format_exc())
        finally:
            db.close()
    stats["battles"] += 1
    stats["steps"] += steps
    return {
        "bugs": dict(bugs),
        "examples": examples,
        "stats": dict(stats),
        "battles_hit": {g: sorted(v) for g, v in battles_hit.items()},
    }


def _decide_checked(player, battle, legal, record, ctx, match_fn, transcript_tail=()):
    """Run the player's real decide(), and also check every action its search returned."""

    captured: list[tuple[Any, dict]] = []
    order = _call_decide(player, battle, captured)
    if captured:
        result, audit = captured[-1]
        _check_result(result, audit, lambda g, d: record(g, f"{ctx} {d}"))
        for wire in result.actions:
            m = match_fn(
                wire,
                battle,
                legal,
                slot_moves=audit.get("root_slot_moves"),
                team_species=audit.get("root_team_species"),
            )
            if m is None and any(
                getattr(mon, "transformed", False) for mon in battle.active_pokemon if mon is not None
            ):
                # Documented mirror gap: our own transformed Pokemon keeps its
                # pre-Transform moveset in the Rust rebuild; decide() degrades to the policy.
                record("known_gap_own_transform", f"{ctx} wire={wire!r}")
            elif m is None:
                legal_msgs = sorted(o.message for o in legal)[:12]
                tail = "\n".join(transcript_tail)
                record("unmatched_search_action", f"{ctx} wire={wire!r} legal[:12]={legal_msgs}\n{tail}")
    return order


def _call_decide(player, battle, captured):
    # The ladder player's decide() resolves the search functions from closure cells, so
    # re-run it with patched cells via its code's free variables.
    fn = player.decide.__func__
    cells = dict(zip(fn.__code__.co_freevars, fn.__closure__ or ()))
    saved = {}
    for name in ("search_public_rust", "search_public_mcts", "search_public_hybrid"):
        cell = cells.get(name)
        if cell is not None:
            saved[name] = cell.cell_contents

            def wrap(*a, __fn=cell.cell_contents, **k):
                out = __fn(*a, **k)
                captured.append(out)
                return out

            cell.cell_contents = wrap
    try:
        return player.decide(battle)
    finally:
        for name, value in saved.items():
            cells[name].cell_contents = value


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--battles", type=int, default=40)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--ladder-share", type=float, default=0.3)
    parser.add_argument("--output", type=Path, default=None)
    parser.add_argument("--only", type=int, nargs="*", default=None, help="replay just these battle indices")
    parser.add_argument("--dump-teams", action="store_true", help="print each battle's teams")
    args = parser.parse_args()

    rng = random.Random(args.seed)
    pool = random_teams(max(4, args.battles * 2), args.seed)
    ladder = [p.read_text().strip() for p in LADDER_TEAMS]
    with tempfile.TemporaryDirectory() as tmpd:
        ckpt = _make_policy_checkpoint(Path(tmpd) / "rand.pt")
        jobs = []
        for bi in range(args.battles):
            pick = lambda: rng.choice(ladder) if rng.random() < args.ladder_share else rng.choice(pool)  # noqa: E731
            jobs.append((bi, pick(), pick(), rng.randint(1, 2**31), str(ckpt)))
        if args.only is not None:
            jobs = [j for j in jobs if j[0] in set(args.only)]
            if args.dump_teams:
                for j in jobs:
                    print(f"b{j[0]}\n  p1: {j[1]}\n  p2: {j[2]}")
        bugs: Counter[str] = Counter()
        stats: Counter[str] = Counter()
        examples: dict[str, list[str]] = {}
        battles_hit: dict[str, list[int]] = {}
        t0 = time.time()
        ctx = mp.get_context("spawn")
        with ctx.Pool(args.workers) as p:
            for out in p.imap_unordered(run_battle, jobs):
                bugs.update(out["bugs"])
                stats.update(out["stats"])
                for g, bis in out["battles_hit"].items():
                    battles_hit.setdefault(g, []).extend(bis)
                for g, ex in out["examples"].items():
                    examples.setdefault(g, [])
                    examples[g].extend(ex[: max(0, 3 - len(examples[g]))])
    report = {
        "battles": args.battles,
        "seed": args.seed,
        "elapsed_s": round(time.time() - t0, 1),
        "stats": dict(stats),
        "bugs": dict(bugs.most_common()),
        "battles_hit": {g: sorted(v) for g, v in battles_hit.items()},
        "examples": examples,
    }
    text = json.dumps(report, indent=2)
    if args.output:
        args.output.write_text(text)
    print(text)
    real = {g: n for g, n in bugs.items() if not g.startswith("known_gap_")}
    return 1 if real else 0


if __name__ == "__main__":
    raise SystemExit(main())
