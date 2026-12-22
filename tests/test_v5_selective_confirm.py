from offline.v5_selective_confirm import measure


def test_confirmation_threshold_requires_paired_gain_and_positive_lower_bound():
    rows = []
    for roster in ("a", "b", "c", "d"):
        rows.append(
            dict(
                roster=[roster],
                candidates=["ref", "blend"],
                terminal=[[0, 1], [0, 1]],
                choices={
                    "reference": {"choice": "ref", "elapsed_seconds": 2},
                    "blend3": {"choice": "blend", "elapsed_seconds": 3},
                },
            )
        )
    assert measure(rows)["promotion_threshold_met"]
    for row in rows:
        row["choices"]["blend3"]["elapsed_seconds"] = 11
    results = measure(rows)
    assert results["unconstrained"]["gain"] == 1
    assert results["deadline"][10]["paired"]["gain"] == 0
    assert not results["promotion_threshold_met"]
