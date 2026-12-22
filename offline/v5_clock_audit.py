"""Audit server-announced battle clocks and client decision time on saved ladder games."""

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import subprocess

import numpy as np

from selfplay.v5_teacher import digest, save_json
from vgc.clock import ClockState, parse_timer_message

LADDER = Path("runs/ladder-v5c-ab")
OUT = Path("runs/v5_clock_audit")
SHOWDOWN = Path("/Users/edmundyu/code/projects/pokemon-showdown")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def distribution(values):
    values = list(values)
    if not values:
        return None
    quantiles = np.percentile(values, [0, 25, 50, 75, 90, 95, 99, 100])
    return dict(
        n=len(values),
        mean=float(np.mean(values)),
        **dict(
            zip(
                ("min", "p25", "p50", "p75", "p90", "p95", "p99", "max"),
                quantiles.tolist(),
                strict=True,
            )
        ),
    )


def load_json(path):
    return json.loads(path.read_text())


def parse_game(game, trace_path, replay_path):
    tag = game["battle_tag"]
    trace, replay = load_json(trace_path), load_json(replay_path)
    require(
        replay["battle_tag"] == tag and replay["format"] == game["format"],
        "Replay identity mismatch",
    )
    messages = replay["messages"]
    decisions = replay["decisions"]
    own = replay["player_username"].casefold()
    rows = []
    for decision, t in zip(decisions, trace, strict=True):
        require(
            t["battle_tag"] == tag
            and decision["turn"] == t["turn"]
            and decision["chosen_order"] == t["chosen_order"],
            "Trace and replay mismatch",
        )
        # Server sends the private timer announcement after its own active request.
        # Search until the next request, since the current announcement may arrive
        # later than the bot's observation cutoff.
        request = decision["request_sequence"]
        require(messages[request][1] == "request", "Missing request")
        payload = json.loads(messages[request][2])
        require(not payload.get("wait") and not payload.get("update"), "Unexpected request replay")
        stop = next(
            (
                i
                for i in range(request + 1, len(messages))
                if len(messages[i]) > 1 and messages[i][1] == "request"
            ),
            len(messages),
        )
        announcements = [
            (i, state)
            for i in range(request + 1, stop)
            if isinstance(state := parse_timer_message(messages[i], now=0), ClockState)
        ]
        require(len(announcements) == 1, f"Expected one server clock per decision: {tag} {request}")
        index, server = announcements[0]
        c = t["notes"]["clock"]
        require(c["turn"] == decision["turn"] and c["battle_tag"] == tag, "Clock identity mismatch")
        require(c["budget_s"] is not None and c["bank_left_s"] is not None, "Unknown client clock")
        switch = bool(re.search(r"(?:^/choose |,\s*)switch\b", decision["chosen_order_wire"]))
        rows.append(
            dict(
                turn=decision["turn"],
                phase=decision["phase"],
                kind=c["decision_kind"],
                voluntary_switch=decision["phase"] == "move" and switch,
                request=request,
                announcement=index,
                cutoff=decision["observation_cutoff"],
                order=decision["chosen_order_wire"],
                server_bank=server.bank_s,
                server_grace=server.grace_s,
                server_turn_cap=server.turn_cap_s,
                client_bank=c["bank_left_s"],
                budget=c["budget_s"],
                elapsed=c["elapsed_ms"] / 1000,
                fallback=c["fallback_reason"],
                trimmed=t["notes"].get("rust_decision", {}).get("budget_trimmed", False),
            )
        )
    # Once grace ends, the decrease between consecutive authoritative bank
    # announcements is the observed charge for the previous request. The final
    # action has no following announcement, so cannot be assigned such a charge.
    for first, second in zip(rows, rows[1:]):
        first["next_bank_decrease"] = (
            first["server_bank"] - second["server_bank"]
            if first["phase"] != "team_preview"
            else None
        )
        require(
            first["next_bank_decrease"] is None or first["next_bank_decrease"] >= 0,
            "Unexpected bank replenishment",
        )
    rows[-1]["next_bank_decrease"] = None
    warnings, inactivity = [], []
    for line in messages:
        if len(line) < 2:
            continue
        raw = "|".join(line[2:])
        if (
            line[1] in ("inactive", "inactiveoff")
            and own in raw.casefold()
            and ("seconds left" in raw or "seconds to reconnect" in raw)
        ):
            warnings.append(raw)
        if "lost due to inactivity" in raw.casefold():
            inactivity.append(dict(text=raw, own=own in raw.casefold()))
    return dict(
        tag=tag,
        arm=trace_path.parent.parent.name,
        won=game["won"],
        opponent=game["opponent"],
        phase_counts=dict(Counter(r["phase"] for r in rows)),
        rows=rows,
        clock_config={k: v for k, v in replay["policy_config"].items() if k.startswith("clock_")},
        source=replay["repository"],
        showdown=replay["showdown"],
        warnings=warnings,
        inactivity=inactivity,
    )


def subset(rows):
    active = [r for r in rows if r["fallback"] == "none"]
    return dict(
        n=len(rows),
        fallbacks=dict(Counter(r["fallback"] for r in rows)),
        server_caps=dict(Counter(r["server_turn_cap"] for r in rows)),
        client_budgets=dict(Counter(r["budget"] for r in rows)),
        elapsed=distribution(r["elapsed"] for r in rows),
        elapsed_without_fallback=distribution(r["elapsed"] for r in active),
        client_budget_remaining=distribution(r["budget"] - r["elapsed"] for r in active),
        server_cap_minus_client_elapsed=distribution(
            r["server_turn_cap"] - r["elapsed"] for r in rows
        ),
        observed_server_bank_decrease=distribution(
            r["next_bank_decrease"] for r in rows if r["next_bank_decrease"] is not None
        ),
        trimmed=sum(r["trimmed"] for r in rows),
    )


def summarize(games):
    rows = [r for g in games for r in g["rows"]]
    timing = []
    for g in games:
        rs = g["rows"]
        timing.append(
            dict(
                tag=g["tag"],
                opponent=g["opponent"],
                won=g["won"],
                decisions=len(rs),
                moves=g["phase_counts"].get("move", 0),
                elapsed=sum(r["elapsed"] for r in rs),
                min_server_bank=min(r["server_bank"] for r in rs),
                last_server_bank=rs[-1]["server_bank"],
                min_client_bank=min(r["client_bank"] for r in rs),
                observed_debit=rs[0]["server_bank"] - rs[-1]["server_bank"],
                max_elapsed=max(r["elapsed"] for r in rs),
                fallbacks=sum(r["fallback"] != "none" for r in rs),
            )
        )
    return dict(
        games=len(games),
        decisions=len(rows),
        wins=sum(g["won"] is True for g in games),
        clock_config=games[0]["clock_config"],
        client_bank_error=distribution(r["server_bank"] - r["client_bank"] for r in rows),
        minimum_announcement_bank=distribution(g["min_server_bank"] for g in timing),
        last_announcement_bank=distribution(g["last_server_bank"] for g in timing),
        minimum_client_bank=distribution(g["min_client_bank"] for g in timing),
        game_elapsed=distribution(g["elapsed"] for g in timing),
        observed_bank_debit=distribution(g["observed_debit"] for g in timing),
        count_moves=distribution(g["moves"] for g in timing),
        count_decisions=distribution(g["decisions"] for g in timing),
        by_phase={
            p: subset([r for r in rows if r["phase"] == p])
            for p in sorted({r["phase"] for r in rows})
        },
        by_kind={
            k: subset([r for r in rows if r["kind"] == k])
            for k in sorted({r["kind"] for r in rows})
        },
        voluntary_switch=subset([r for r in rows if r["voluntary_switch"]]),
        move_without_switch=subset(
            [r for r in rows if r["phase"] == "move" and not r["voluntary_switch"]]
        ),
        timer_warnings=[dict(tag=g["tag"], messages=g["warnings"]) for g in games if g["warnings"]],
        inactivity=[dict(tag=g["tag"], messages=g["inactivity"]) for g in games if g["inactivity"]],
        fallbacks=[
            dict(tag=g["tag"], row=r) for g in games for r in g["rows"] if r["fallback"] != "none"
        ],
        slowest_games=sorted(timing, key=lambda g: g["elapsed"], reverse=True)[:10],
        lowest_bank_games=sorted(timing, key=lambda g: g["min_server_bank"])[:10],
        longest_games=sorted(timing, key=lambda g: g["decisions"], reverse=True)[:10],
        worst_decisions=sorted(
            [dict(tag=g["tag"], row=r) for g in games for r in g["rows"]],
            key=lambda d: d["row"]["elapsed"],
            reverse=True,
        )[:10],
    )


def pin(showdown, games):
    commit = subprocess.check_output(
        ["git", "-C", str(showdown), "rev-parse", "HEAD"], text=True
    ).strip()
    require(
        not subprocess.check_output(
            ["git", "-C", str(showdown), "status", "--porcelain"], text=True
        ).strip(),
        "Showdown checkout dirty",
    )
    require(
        all(g["showdown"] == dict(commit=commit, dirty=False) for g in games),
        "Recorded Showdown revision differs",
    )
    paths = ["config/formats.ts", "data/rulesets.ts", "server/room-battle.ts"]
    texts = [(showdown / p).read_text() for p in paths]
    require(
        'name: "[Gen 9 Champions] VGC 2026 Reg M-D"' in texts[0]
        and "'Flat Rules', 'VGC Timer', 'Open Team Sheets'" in texts[0],
        "Missing format timer rule",
    )
    marker = texts[1].split("vgctimer: {", 1)[1].split("speciesclause:", 1)[0]
    values = {k: int(v) for k, v in re.findall(r"Timer ([\w ]+) = (\d+)", marker)}
    require(
        values
        == {
            "Starting": 420,
            "Grace": 90,
            "Add Per Turn": 0,
            "Max Per Turn": 55,
            "Max First Turn": 90,
        },
        "Changed VGC timer",
    )
    require(
        "'Timeout Auto Choose'" in marker and "'DC Timer Bank'" in marker, "Changed expiry rules"
    )
    tick = int(re.search(r"const TICK_TIME = (\d+)", texts[2]).group(1))
    return dict(
        revision=commit,
        sources={p: digest(showdown / p) for p in paths},
        timer=values,
        tick=tick,
        timeout_auto_choose=True,
        disconnect_bank=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--ladder", type=Path, default=LADDER)
    parser.add_argument("--showdown", type=Path, default=SHOWDOWN)
    args = parser.parse_args()
    records = [
        json.loads(s) for s in (args.ladder / "ladder.jsonl").read_text().splitlines() if s.strip()
    ]
    require(
        len(records) == len({r["battle_tag"] for r in records}) == 300, "Incomplete ladder ledger"
    )
    games = []
    for record in records:
        trace = Path(record["trace_path"])
        replay = Path(record["state_replay_path"])
        # Ledger contains absolute paths; rebase on the supplied saved-run directory.
        trace = args.ladder.joinpath(*trace.parts[-3:])
        replay = args.ladder.joinpath(*replay.parts[-3:])
        games.append(parse_game(record, trace, replay))
    arms = {a: [g for g in games if g["arm"] == a] for a in sorted({g["arm"] for g in games})}
    require(len(arms) == 3 and all(len(g) == 100 for g in arms.values()), "Incomplete ladder arms")
    require(
        all(
            all(g["clock_config"] == group[0]["clock_config"] for g in group)
            for group in arms.values()
        ),
        "Clock settings changed",
    )
    OUT.mkdir(parents=True, exist_ok=True)
    save_json(OUT / "decisions.json", games)
    result = dict(
        showdown=pin(args.showdown, games),
        ledger_sha256=digest(args.ladder / "ladder.jsonl"),
        arms={a: summarize(g) for a, g in arms.items()},
    )
    save_json(OUT / "summary.json", result)
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
