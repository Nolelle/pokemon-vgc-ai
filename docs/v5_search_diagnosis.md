# Why extra opponent replies did not reliably improve V5

**Keep the original eight-reply search in production. The next candidate is the same search with less concentrated opponent probabilities.** Four diagnostics on the latest 200 rated games identify a mismatch between prediction and planning. They do not establish a single cause for the earlier 55–45 versus 47–53 records. The original win-rate difference itself had a 95% interval spanning zero.

## What the search does

1. V5 ranks the opponent's legal actions using the same policy it would use to choose its own moves from the other side's modeled position. That distribution reflects V5's preferences and can be a poor prediction of human play. See [the probability audit](v5_diagnose_priors.md).
2. Search gives half its weight to that distribution and half to an opponent countering our strategy. In a matched replay, expanding from eight to 24 changed the choice in just 1/396 decisions under the predicted distribution alone, versus 70/396 at the current setting. The extra columns carried 0.98% of forecast probability but 53.02% of the counter-strategy weight. A rare reply can matter strategically. These counter-strategy weights are not predicted frequencies. See [the response-weight audit](v5_diagnose_risk.md).
3. A strong counter matters most if the forecast of its consequences is accurate. The [value audit](v5_diagnose_value.md) found useful outcome predictions overall but considerable opening uncertainty. There was no clear difference in forecast accuracy between widths. Predicting which side is ahead is easier than identifying which of two plausible moves will win.
4. The [override audit](v5_diagnose_regret.md) found both successful and harmful interventions. In 66 compatible changed decisions the estimated average improvement over the raw policy was +2.18 points (−3.13 to +6.71). A separate set of 46 comparable width changes scored +0.14 points (−6.25 to +6.66) in paired continuations. Both depend on simulated hidden sets and future play. They are not human counterfactual outcomes.

## What to test next

| Eight-reply setting | Wins in the same 96 matchups | Estimated gain over original | Approximate 95% interval in points |
| --- | ---: | ---: | ---: |
| Original, half forecast and half counter | 73 | — | — |
| Forecast alone | 72 | −1.04 | −13.07 to +10.99 |
| Counter alone | 68 | −5.21 | −13.87 to +3.45 |
| Less concentrated forecast, original blend | 76 | +3.13 | −4.35 to +10.60 |

These were three paired comparisons, 576 simulated games total including repeated controls. Every control reproduced the same 96 reference trajectories. All used the [reconstructed roster panel](v5_coverage_pool.md). See [the extreme weights](v5_diagnose_expected.md) and [the calibrated comparison](v5_diagnose_flat.md). The intervals are exploratory and unadjusted for multiple comparisons. The roster panel was more predictable than ladder play.

For a fresh rated experiment, freeze the earlier fitted exponent of 0.10 on the eight selected opponent probabilities, renormalize within each world, and keep the existing 50% counter weight, checkpoint, team and clock. Compare against original in randomized blocks and record paired original versus calibrated choices, opponent identity scores and outcomes. The present experiments support this as a candidate, with no evidence yet of higher rated wins.
