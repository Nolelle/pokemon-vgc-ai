# V5 search width study

Screen widths 8, 12, 16 and 24 per side on 192 fresh decisions from turns 2–5, grouped by 48 development rosters. Use the ladder V5 C model with 10 hypothetical teams, four random futures, two turns and 2,000 solver iterations. Retain the current probability filter so we can measure how much a larger cap actually changes. Count actual own and opposing actions separately. Select by paired terminal score at a conservative 10-second stopping budget and report unrestricted results. Search times during parallel work are estimates under contention. A missed cutoff uses the network choice in this simulation.

Only a positive screen result warrants fresh confirmation. Require at least half a percentage point over the original in independent paired outcomes with a positive 95% lower bound, accounting for multiple finalists, and an affordable deadline profile before adopting teacher labels. Prediction improvements alone do not qualify. No ladder games.

A separate pilot showed that a cap of 24 still admitted only four own actions. Add two controls before screening, full8 and full16, which remove the one-percent own action filter with joint action caps of eight or sixteen on each side. The available legal actions can still be fewer. Check the revised full-bank 11.6-second budget as a secondary comparison.

The only positive 10-second screen challenger is full8. Freeze the comparison with the original filter over four independent 192-position panels (62260000, 63260000, 64260000, 65260000), 24 paired continuations each. Pool by opposing roster across all panels. Account for the separate selective blend finalist by requiring a two-sided 97.5% interval above zero plus the half-point gain under the conservative 10-second cutoff. Also check unrestricted and 11.6-second results.

## Results

Keep the original eight-action cap and probability filter. Screening used 8,184 distinct terminal branches across 192 positions. Each scenario uses its own set of opponent columns. Counts below average the actual rows over positions and the opponent columns over worlds within positions. The last two columns show changes in percentage points against the original score of 74.41%.

| Configuration | Own rows | Opposing columns | Change at 10 seconds | Change without cutoff |
|---|---:|---:|---:|---:|
| 8 | 5.36 | 7.83 | Reference | Reference |
| 12 | 5.88 | 11.51 | −0.46 | +0.02 |
| 16 | 6.20 | 15.16 | −1.78 | −0.74 |
| 24 | 6.59 | 22.41 | −2.63 | −0.59 |
| 8 without the own probability filter | 7.95 | 7.83 | +0.72 | +0.72 |
| 16 without the own probability filter | 15.74 | 15.16 | −3.47 | −0.13 |

The original code normally keeps the top two legal choices plus sufficiently likely alternatives and some distinct plans. Increasing the cap mostly added opponent responses. At 24 only one of 192 unrestricted selections was absent from the original mapped own choices. Removing the filter at eight selected 17 previously excluded moves. Parallel timings include contention. The retrospective cutoff uses the raw actor if search misses the deadline. The isolated wider implementation changes only the two local Python action limits and checks eight-action parity against unmodified search in every shard. Actual live limits are unchanged.

## Independent confirmation

Four fresh panels produced 28,800 distinct terminal branches on 768 positions. Win points rose from 75.34% to 75.62%, a gain of 0.28 percentage points (nominal 95% interval −0.37 to +0.93, adjusted interval −0.46 to +1.02). Panel gains were −0.65, +0.59, +1.52 and −0.33 points. The result was +0.27 excluding duplicate observations, +0.28 at 11.6 seconds and +0.27 unrestricted. The candidate selected 68 previously unavailable moves without the deadline. Under the ten-second cutoff it changed 90 decisions, with 41 improvements, 36 losses and 13 ties among those changes. Average measured time rose from 2.54 to 3.85 seconds. One unfiltered decision exceeded ten seconds.

No configuration qualified for teacher training. The studies assess isolated decisions against frozen V5 continuations on one team and 48 development rosters. See [the selective extension study](v5_selective.md), [the ladder opponent model](v5_human.md) and [the clock fix](v5_clock_audit.md).

## Reproduction

Use the project virtual environment. Run `.venv/bin/python -m offline.v5_width screen --shard N` for N from 0 through 3 in parallel and verify with `.venv/bin/python -m offline.v5_width screen --verify`. For each confirmation seed S listed above use `.venv/bin/python -m offline.v5_width confirmS --seed S --shard N --arms 10x4 full8` and verify each confirmS tag before aggregating with `.venv/bin/python -m offline.v5_width_report`. Saved decisions are reused on resume. For fresh timing use a fresh run location. Evidence is in runs/v5_width including pooled.json.
