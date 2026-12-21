# Matched public search experiments

Before collection, fix four panels of 192 positions from the previous development pool, turns 2–5, 12 paired terminal draws per position. Compare the same six-layer model at two, three and four turns (four public hypotheses and two random futures). At two turns also test doubling the hypotheses alone, doubling the futures alone and doubling both. Retain the same eight-action limit, same root search seed and same simulator randomness across final choices. Verify actual hypothesis counts and mapped action lists. These are offline single-decision comparisons. Timings include instrumentation and parallel contention.

Use actual win points versus two-turn search, averaged by position and clustered by opposing roster across panels. Require at least one point of gain and a positive lower bound after accounting for the five comparisons before recommending higher budgets. Report nominal 95% intervals too. Check move ranking against the simulated final scores as a secondary diagnostic. Exclude these panels from fitting blends.

## Results

Four panels produced 768 verified positions and 49,176 terminal branches. An opponent scenario is a plausible hidden team and set configuration inferred from public information. Each future uses different simulator randomness. The table gives the change from the reduced two-turn baseline in percentage points. Times are instrumented seconds per decision on a shared machine.

| Turns | Scenarios | Futures | Score | Change (nominal 95% interval) | Decisions changed | Seconds |
|---:|---:|---:|---:|---:|---:|---:|
| 2 | 4 | 2 | 74.25% | Baseline | 0 | 0.78 |
| 3 | 4 | 2 | 74.65% | +0.40 [−0.26, +1.07] | 203 | 1.13 |
| 4 | 4 | 2 | 74.54% | +0.29 [−0.56, +1.15] | 240 | 1.39 |
| 2 | 4 | 4 | 74.78% | +0.53 [−0.04, +1.11] | 129 | 1.42 |
| 2 | 8 | 2 | 74.83% | +0.58 [+0.04, +1.11] | 106 | 1.48 |
| 2 | 8 | 4 | 75.24% | +0.99 [+0.36, +1.61] | 154 | 2.75 |

Only the combined increase retained a positive interval after a Bonferroni correction for five comparisons (+0.17 to +1.81 points). The unrounded gain of 0.9874 points missed the one-point target. Actual scenario counts averaged 3.97 and 7.89. Wider scenarios can change the first hypothesis or legality across hypotheses, changing mapped action lists on 45 positions. We included extra selected actions in the terminal runs. On the 723 identical lists the combined gain remained +0.89 [+0.27, +1.50]. No mapping fallbacks. The equilibrium score agreed with 60.7% of resolved pair preferences at baseline and 61.9% under the combined increase, with potentially different pairs.

All observations and raw actions were replayed. We verified saved matrices against derived values and sampled choices, checked legal action sets, matched schedules and reran 48 searches without the capture wrapper. The simulator opponent and later moves were sampled from frozen V5. The 10-scenario, four-future ladder setup in ladder/v5_blocks.py is already larger than this experiment. Keep those settings. These outcomes cannot establish an Elo change or a benefit above the ladder budget.

## Reproduction

Run `.venv/bin/python -m offline.v5_probe SEED` once per seed (41260000, 42260000, 43260000, 44260000) in a fresh output location, then `.venv/bin/python -m offline.v5_probe_report` to verify and regenerate runs/v5_probe/summary.json. The four-position smoke test is excluded. See [value accuracy](v5_value_audit.md) and [blends](v5_blend.md).
