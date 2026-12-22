# Blending V5 move scores

The incumbent search already combines public simulations, payoff estimates and a probability distribution over actions. This study compares an equal-weight combination and a learned-weight combination of eight scoring methods using the same incumbent candidate actions in each position. Both select the action with the largest combined score.

| Input | Final learned weight |
|---|---:|
| Raw network choice | 0.00% |
| Incumbent sampled choice | 7.60% |
| Expected payoff | 27.17% |
| Equilibrium payoff | 7.97% |
| Worst reply | 12.70% |
| Learned payoff regression | 35.47% |
| Full solver probability | 9.07% |
| Highest solver probability choice | 0.00% |

Every input is ranked within a root position, from zero to one using averaged ranks for ties. Raw, current and deterministic choices use one vote for their chosen action and zero elsewhere before ranking. A constant column gives every action zero. Duplicate mapped wires use the maximum of their payoff scores and sum their probability. Only incumbent mapped wires and the raw legal choice are eligible. Raw receives the lowest payoff rank if the incumbent did not map it. Ties break by the original incumbent mapped action order, then raw if it was absent. Mapping fallback uses raw. The equal blend gives each input one-eighth of the vote.

The learned regression uses the seven public features from `offline/v5_scoring.py`. Its within-position training removes each root's mean score and outcome, dividing by the square root of its candidate count. The second stage fits nonnegative blend coefficients to within-position differences in empirical terminal win points with the same position weighting. A fixed 0.001 ridge penalty limits instability from correlated scores. Positive weights are normalized to sum to one. The learned input for each training panel is itself predicted by a model trained on other panels, removing matching observations. The final deployed regression and weight vector fit only the four previous scoring panels, with repeated observations deduplicated. This uses the sampled incumbent choice as a public input, so changing its random seed may change the combination.

## Old-panel validation

For each of the four previous panels, hold it out from both training stages before predicting its decisions. Exclude cross-panel duplicate observations from training. The 768 held-out roots give these paired results, with approximate 95% intervals clustering by opposing roster across panels.

| Method | Terminal win points | Difference from incumbent, percentage points |
|---|---:|---:|
| Incumbent | 74.60% | Reference |
| Equal combination | 74.59% | −0.01 [−0.31, +0.28] |
| Learned combination | 74.58% | −0.02 [−0.59, +0.55] |
| Refit learned score alone | 74.69% | +0.09 [−0.66, +0.84] |
| Expected payoff | 74.80% | +0.21 [−0.65, +1.06] |
| Equilibrium payoff | 74.85% | +0.25 [−0.40, +0.90] |

The old-panel combinations are exploratory and both show no reliable change. The methods were established using those same historical panels, so the reserved fresh games are the test of the frozen weights. This comparison establishes single-position performance under the terminal continuation model only.

## Reproduction

Run these from the project root using the existing virtual environment.

- `.venv/bin/python -m offline.v5_blend old` reproduces the nested validation before the probe's outcomes. Output is `runs/v5_blend/old_validation.json`.
- `.venv/bin/python -m offline.v5_blend prepare --seeds SEED` freezes decisions from that probe panel's `roots.json` as it arrives. All four panels are the default if `--seeds` is omitted. The shared `runs/v5_blend/model.json` was written before the new panels' roots were available and records source and training hashes.
- `.venv/bin/python -m offline.v5_blend evaluate` records new paired scores in `runs/v5_blend/summary.json` only after the new panels finish. It recomputes and verifies frozen decisions and confirms that pre-terminal rows did not change. It rejects repeated game seeds, invalid terminal outcomes, and inconsistent plans. The report contains all roots and an additional subset excluding observed hashes present in training or repeated within the new panels.

No live setting is changed. The probe generator and its independent terminal continuation are verified by the probe study owner. The blend scorer validates the artifact boundary it consumes.

## Fresh evaluation

All four sets of choices were frozen before the corresponding terminal results were saved. Against the reduced two-turn baseline (74.25%), equal weighting scored 74.44%, changing 37 of 768 decisions (+0.18 percentage points, approximate 95% interval −0.22 to +0.58). Learned weighting scored 74.32%, changing 118 (+0.07, −0.45 to +0.58). After excluding repeated and training observations, the gains on 757 positions were +0.19 and +0.07. Neither showed a reliable improvement. The eight inputs share much of their information. In particular, the equal blend retained the baseline choice 95% of the time. Keep current selection. See [matched search results](v5_probe.md).
