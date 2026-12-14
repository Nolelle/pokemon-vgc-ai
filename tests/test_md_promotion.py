"""Protect the evidence and the one-time reserved confirmation."""

import json
from collections import Counter, defaultdict

import pytest

from offline import md_promotion as promotion


def rows():
    return [{"archetype": f"style-{i % 4}"} for i in range(48)]


def journal_job():
    return promotion.schedule(rows(), 121203, 1)[0]


def record(job, mode, leg, score, latency=1.0):
    candidate = mode == "general" or leg == 0
    audit = dict(timeout=False, stages=[], new_pick=False)
    return dict(
        **job,
        id=job["pair_index"],
        leg=leg,
        score=score,
        turns=1,
        preview_s={"p1": 0.1, "p2": 0.1},
        candidate=[latency] if candidate else [],
        baseline=[1.0] if candidate else [1.0, 1.0],
        wide_decisions=[dict(turn=1, elapsed_s=latency, wide=audit)] if candidate else [],
    )


@pytest.mark.parametrize(
    ("problem", "message"),
    [
        ("missing", "Incomplete general journal"),
        ("duplicate", "Duplicate pair"),
        ("error", "recorded error attempts"),
        ("schedule", "Schedule mismatch"),
        ("timings", "invalid candidate timings"),
        ("wide", "shows width expansion"),
    ],
)
def test_journal_blocks_invalid_evidence(tmp_path, problem, message):
    job = journal_job()
    first, second = (record(job, "general", leg, 1 - leg) for leg in (0, 1))
    records = [first, second]
    if problem == "missing":
        records.pop()
    elif problem == "duplicate":
        records.append(first)
    elif problem == "error":
        records.append(dict(first, error="failed to play"))
    elif problem == "schedule":
        second["rng"] += 1
    elif problem == "timings":
        second["candidate"].append(float("nan"))
    elif problem == "wide":
        second["wide_decisions"][0]["wide"]["stages"] = [dict(rows=12)]
    (tmp_path / "settings.json").write_text(json.dumps(dict(mode="general", schedule=[job])))
    (tmp_path / "games.jsonl").write_text("".join(json.dumps(r) + "\n" for r in records))
    with pytest.raises(ValueError, match=message):
        promotion.read_journal(tmp_path, "general", [job])


def test_paired_results_and_timing_gates():
    jobs = promotion.schedule(rows(), 121203, 1)
    general_pairs = [
        (record(job, "general", 0, 1, 9.0 if i == 0 else 1.0), record(job, "general", 1, 0.5))
        for i, job in enumerate(jobs)
    ]
    compare = promotion.mode_report(general_pairs, "general", False)
    assert compare["strength"]["candidate_score"] == 0.75
    assert compare["serial_recheck_decisions"] == [dict(id=0, leg=0, turn=1, elapsed_s=9.0)]
    assert compare["passed"]
    general_pairs[0][0]["wide_decisions"][0]["wide"]["timeout"] = True
    assert not promotion.mode_report(general_pairs, "general", False)["passed"]

    ladder_pairs = [
        (record(job, "ladder", 0, 1), record(job, "ladder", 1, 1 if i % 4 else 0))
        for i, job in enumerate(jobs)
    ]
    compare = promotion.mode_report(ladder_pairs, "ladder", True)
    assert compare["strength"]["candidate_score"] == 1
    assert compare["strength"]["baseline_score"] == 0.75
    assert compare["strength"]["gain"] == 0.25
    assert compare["strength"]["pair_outcomes"] == {"gain": 12, "unchanged": 36}
    assert compare["passed"]
    ladder_pairs[0][0]["candidate"] = [10.1]
    assert not promotion.mode_report(ladder_pairs, "ladder", True)["passed"]


def test_reserved_schedule_clusters_and_balances_all_teams():
    schedule = promotion.final_schedules(rows())
    general, ladder = schedule["general"], schedule["ladder"]
    groups = defaultdict(list)
    for job in general:
        groups[tuple(sorted((job["partner"], job["opponent"])))].append(job)
    assert len(groups) == 24
    assert sorted(team for group in groups for team in group) == list(range(48))
    for games in groups.values():
        assert len(games) == len({(job["seat"], job["opponent"]) for job in games}) == 4
    assert Counter(job["opponent"] for job in ladder) == dict.fromkeys(range(48), 4)
    assert len({tuple(job["seed"]) for job in general + ladder}) == len(general + ladder)
    assert schedule == promotion.final_schedules(rows())


def test_reserved_plan_requires_two_passes_and_current_identity(tmp_path, monkeypatch):
    monkeypatch.setattr(promotion, "PLAN_DIR", tmp_path / "plan")
    screen, confirm = tmp_path / "screen", tmp_path / "confirm"
    good = dict(passed=True, identity={"device": "cpu"}, journals={"a": "good"})
    evidence = {"screen": good, "confirm": dict(good, passed=False)}
    monkeypatch.setattr(promotion, "screen", lambda _, stage: evidence[stage])
    monkeypatch.setattr(promotion, "current_identity", lambda source: source)
    reserve_reads = []

    def reserved():
        reserve_reads.append(True)
        return rows(), [str(i) for i in range(48)], "ladder", "reserved-hash"

    monkeypatch.setattr(promotion, "final_pool", reserved)
    with pytest.raises(ValueError, match="confirm did not pass"):
        promotion.freeze(screen, confirm)
    evidence["confirm"] = dict(good, identity={"device": "mps"})
    with pytest.raises(ValueError, match="identities must match"):
        promotion.freeze(screen, confirm)
    assert not reserve_reads
    evidence["confirm"] = good
    frozen = promotion.freeze(screen, confirm)
    assert frozen["games"] == {"general": 192, "ladder": 384}
    plan = promotion.read_frozen(frozen["freeze_id"])
    assert promotion.validate_frozen_inputs(plan)[1] == "ladder"
    with pytest.raises(ValueError, match="already frozen"):
        promotion.freeze(screen, confirm)
    with pytest.raises(ValueError, match="fingerprint differs"):
        promotion.read_frozen("wrong")
    evidence["confirm"] = dict(good, journals={"a": "changed"})
    with pytest.raises(ValueError, match="differ from the frozen plan"):
        promotion.validate_frozen_inputs(plan)
