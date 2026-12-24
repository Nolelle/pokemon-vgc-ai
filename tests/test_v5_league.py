"""The league must never train on test teams, and its stop rule must do what the plan says."""

import json
import sys
from pathlib import Path

import numpy as np
import pytest

from selfplay import run_v5_league as runner
from selfplay import train_v5_league as league
from selfplay import varied_teams as vt
from selfplay.league_opponents import Results
from selfplay.run_v5_league import verdict

POOL = Path("runs/v5_campaign_long/meta.json")


@pytest.mark.skipif(not (POOL.exists() and vt.LADDER.exists()), reason="needs local team pools")
def test_varied_teams_exclude_test_rosters_and_stay_coherent():
    closed = vt.held_out()
    rows = vt.sources(json.loads(POOL.read_text())["train"])
    maker = vt.VariedTeams(rows, 3)
    known = {m for t, _ in rows for m in t.split("]")}
    stones = {
        vt.roster(t): sum(vt._parts(m)[1] in maker.stones for m in t.split("]")) for t, _ in rows
    }
    for _ in range(2000):
        team = maker.draw()
        members = team.split("]")
        items = [i for i in (vt._parts(m)[1] for m in members) if i]
        assert vt.roster(team) not in closed
        assert vt.roster(team) in stones
        assert set(members) <= known
        assert len(items) == len(set(items))


def test_opponents_that_win_are_met_more_often_and_none_is_dropped():
    r = Results()
    r.add("easy", 400, 360)
    r.add("hard", 400, 160)
    easy, hard = r.shares(["easy", "hard"])
    assert hard > 3 * easy > 0
    assert np.isclose(easy + hard, 1)


def test_stop_rule():
    def c(games, start, earlier):
        return dict(
            games=games,
            against_start=[start, start - 1, start + 1],
            against_earlier=earlier and dict(score=[earlier, 0, 0]),
        )

    assert verdict([c(500_000, 40, None)]) is None
    assert verdict([c(500_000, 48, None), c(1_000_000, 48, None)]) == "worse"
    assert verdict([c(2_000_000, 52, 50), c(2_500_000, 52, 50)]) is None
    assert verdict([c(2_500_000, 52, 50), c(3_000_000, 52, 50)]) == "flat"
    assert verdict([c(3_000_000, 52, 50), c(3_500_000, 52, 52)]) is None


def test_a_stopped_run_continues_only_when_told_to(tmp_path, monkeypatch):
    folder = tmp_path / "7"
    folder.mkdir()
    trained = []

    def check(folder, games, *_):
        trained.append(games)
        row = dict(games=games, against_start=[45, 44, 46], against_earlier=None)
        (folder / f"check_ladder_{games}.json").write_text(json.dumps(row))

    monkeypatch.setattr(runner, "ROOT", tmp_path)
    monkeypatch.setattr(runner, "check", check)
    monkeypatch.setattr(runner.subprocess, "run", lambda *a, **k: None)

    def run(*extra):
        monkeypatch.setattr(sys, "argv", ["x", "--seed", "7", "--games", "3000000", *extra])
        runner.main()

    run()
    assert trained == [500_000, 1_000_000]
    with pytest.raises(SystemExit):
        run()
    run("--after-stop")
    assert trained == [500_000, 1_000_000, 1_500_000, 2_000_000]


def test_own_past_versions_are_used_capped_and_keep_the_start():
    c = dict(start="start", others=["o"], people=["p"], pattern=[["past"] * 5, ["recent"] * 5])
    assert set(league.choose(c, Path("run"), 0, 1, Results())) == {"start"}
    seen = [
        f for i in range(40_000, 40_400, 2) for f in league.choose(c, Path("run"), i, 1, Results())
    ]
    assert len(set(seen)) == league.OLDER + 1
    assert 0.2 < seen.count("start") / len(seen) < 0.3
    late = league.choose(c, Path("run"), 40_001, 1, Results())
    assert set(late) == {"run/policy_8000000.pt"}
