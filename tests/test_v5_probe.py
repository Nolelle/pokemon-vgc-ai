"""Check matching across depth changes and accounting for different legal sets."""

from copy import deepcopy
import pytest

from offline.v5_probe import ARMS, compare
from offline.v5_probe_report import summary


def test_depth_cannot_change_public_opponent_draws():
    a = dict(
        actions=["a"],
        mapped_actions=["a"],
        worlds=[dict(obs_sha256="same", columns=["x"], priors=[1], weight=1)],
    )
    b = deepcopy(a)
    b["worlds"][0]["columns"] = ["y"]
    with pytest.raises(ValueError, match="World changed"):
        compare(a, b, "depth4")


def test_wider_world_difference_included_but_excluded_from_matched_subset():
    search = dict(
        mapped_actions=["a"],
        choice="a",
        worlds=[{}],
        seconds=1,
        fallback=False,
        values={"equilibrium": [0]},
    )
    rows = [
        dict(
            roster=[team],
            candidates=["a", "b"],
            terminal=[[0, 1]],
            searches={name: deepcopy(search) for name in ARMS},
        )
        for team in "ABC"
    ]
    rows[0]["searches"]["worlds"].update(mapped_actions=["b"], choice="b")
    result = summary(rows)["worlds"]
    assert result["difference"]["gain"] == pytest.approx(1 / 3)
    assert result["matched"]["n"] == 2 and result["matched"]["gain"] == 0
