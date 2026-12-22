"""Replay the old rounding boundary against the corrected guard and stress-test observed game lengths."""

import json
from pathlib import Path

from selfplay.v5_teacher import save_json
from vgc.clock import Budget, ClockState, TICK_S, budget_seconds
from vgc.models import PolicyConfig


def historical(clock, kind, cfg, now):
    current = budget_seconds(clock, kind, cfg, now=now)
    if current.seconds is None or kind == "preview":
        return current
    bank = clock.bank_now(now)
    n = max(1, cfg.clock_assumed_remaining_decisions)
    margin = cfg.clock_safety_margin_s
    room = clock.turn_cap_now(now) - margin
    share = (bank - margin) / n - max(TICK_S, cfg.clock_reserve_per_decision_s)
    share = (share // TICK_S) * TICK_S
    if share <= TICK_S or room <= 0:
        return Budget(seconds=0.0, kind=kind, bank_left_s=bank, fallback_only=True)
    cap = {
        "normal": cfg.clock_cap_normal_s,
        "critical": cfg.clock_cap_critical_s,
        "forced_switch": cfg.clock_cap_forced_switch_s,
    }[kind]
    return Budget(seconds=min(share, room, cap), kind=kind, bank_left_s=bank)


def main():
    source = Path("runs/v5_clock_audit")
    games = [
        g
        for g in json.loads((source / "decisions.json").read_text())
        if g["arm"].startswith("arm_c")
    ]
    rows = [r for g in games for r in g["rows"] if r["kind"] != "preview"]
    cfg = PolicyConfig()
    result = {}
    for name, fn in [("original", historical), ("smooth", budget_seconds)]:
        budgets = [
            fn(ClockState(r["client_bank"], r["server_turn_cap"]), r["kind"], cfg, now=0.001)
            for r in rows
        ]
        result[name] = dict(
            fallback=sum(b.fallback_only for b in budgets),
            rescued_seconds=[
                b.seconds for r, b in zip(rows, budgets, strict=True) if r["fallback"] != "none"
            ],
        )
    # Assume every action consumes its entire budget plus one extra server tick.
    # Preview is covered by grace. This stress case does not model changed game lengths.
    result["stress"] = {}
    for limit in [10, 15, 20]:
        banks = [
            420
            - sum(
                (4 if r["kind"] == "forced_switch" else limit) + TICK_S
                for r in g["rows"]
                if r["kind"] != "preview"
            )
            for g in games
        ]
        result["stress"][limit] = dict(minimum=min(banks), below_margin=sum(b < 5 for b in banks))
    print(result)
    save_json(Path("runs/v5_scale/clock_trial.json"), result)


if __name__ == "__main__":
    main()
