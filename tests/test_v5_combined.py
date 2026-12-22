"""Selected search must never use a late result or read the final win when deciding."""

from offline.v5_combined import score, KEYS


def test_last_completed_choice_and_original_records():
    rows = []
    for roster in ["a", "b"]:
        timings = [1, 4, 8, 9, 12]
        rows.append(
            dict(
                roster=[roster],
                raw="raw",
                candidates=["raw", "base", "first", "deeper"],
                terminal=[[0, 0.5, 1, 0]],
                searches={
                    k: dict(choice=c, elapsed_seconds=t)
                    for k, c, t in zip(
                        KEYS, ["base", "first", "deeper", "deeper", "deeper"], timings, strict=True
                    )
                },
            )
        )
    result = score(rows, KEYS, 10)
    assert result["10xlong"]["score"] == 1
    assert result["10xblend"]["score"] == 0
    assert score(rows, KEYS, 3)["10xlong"]["score"] == 0
    assert rows[0]["searches"]["10xlong"]["choice"] == "deeper"
