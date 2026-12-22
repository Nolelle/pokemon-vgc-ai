# Learning to rank actions from public search matrices

The nonlinear reranker selected on old scoring panels gained 0.31 percentage points on the separate 768-position probe. The approximate 95% interval was −0.21 to +0.84 points. A simpler rich-feature linear model gained 0.38 points with a similarly uncertain interval. Neither establishes a reliable advantage over current search, so retain the incumbent.

## Training and separation

The four existing `runs/v5_scoring` panels each contain 192 positions, for 768 total. These are the only training outcomes used. One duplicated public observation was removed, leaving 767 roots. The training program assigns the 48 opposing rosters to four fixed folds, holding out every game against a roster in the same fold. Any observation hash repeated across folds is also excluded from the fitting fold. Scales and parameters are fitted separately within each training fold. No opponent identity is a predictor.

Every feature comes from the incumbent search record at a decision. Its seven original features are expected, equilibrium and worst payoff, payoff variation across worlds and replies, solver probability and whether the raw policy selected the action. The expanded inputs include total payoff variation, minimum and maximum world-average payoff, weighted world extrema, worst world-average disadvantage, weighted rank and top-action frequency across opponents, maximum and squared regret (payoff loss versus the best action under a world/reply), weighted payoff quantiles, log solver probability, current choice indicator, switch/Mega/pass counts and original candidate rank. Each of the resulting 26 indicators also receives a tie-aware within-root rank, for 52 candidate features.

There are 13 public-context features describing turn, candidate count, payoff spread, expected-payoff gap, solver concentration, matrix uncertainty and opponent HP and bench size. These can help the model decide when given indicators are more dependable. No future action or terminal result is included in the input vectors. The only actions the new rankers consider are valid incumbent-mapped wires. The raw policy is used when the incumbent falls back. Additional candidates from wider probe arms never enter the ranking.

Three models and confidence gates were declared and compared on the training folds:

- Rich linear regression with 52 coefficients. It learns the observed difference in average win points between two candidate actions.
- Context-sensitive pairwise model with 143 coefficients. It adds interactions between the original seven score indicators and the 13 context features.
- Nonlinear pairwise model with a linear path and a 16-unit tanh hidden layer, totaling 1,137 parameters. It receives the 52 candidate features and 13 context features.

Pairwise labels count the matched terminal repeats where one action beats the other, with tied outcomes counting half. Every position has the same total fitting weight, regardless of the number of candidate pairs. The pairwise models use logistic loss, and rich linear uses squared error; both penalize large coefficients (ridge 0.01, 0.02 for the nonlinear model). All training uses CPU with one thread. A fixed set of thresholds from zero to 0.40 was applied to the predicted score gain over the incumbent. These thresholds are on the model's ranking scale. Pairwise log odds are divided by four to approximate a preference-probability difference near equality. The resulting score is not a calibrated probability.

The highest old out-of-fold win score was chosen as the single primary comparison. The model, thresholds, old-fold results and input hashes were saved before reading any probe terminal outcome. All choices were then generated and saved from the already existing probe `roots.json` files. The four probe panels were generated previously and are a separate retrospective dataset. Their outcomes were never used to choose or fit the reranker. No test-derived adaptation was made.

## Old grouped validation

| Model | Best old gate | Decisions changed | Gain over incumbent, pp (95% interval) |
|---|---:|---:|---:|
| Rich linear | 0.02 | 100 | +0.261 [−0.236, +0.757] |
| Context pairwise | 0.02 | 118 | +0.261 [−0.196, +0.717] |
| Nonlinear pairwise | 0 | 185 | +0.272 [−0.441, +0.984] |

All three old-fold results were inconclusive. The nonlinear pairwise ranker at zero gate was frozen as primary because it gave the highest score across old held-out rosters. Ungated alternatives are secondary diagnostics. The frozen primary chooses the best-scored mapped action, retaining incumbent on ties.

## Independent probe outcomes

Measured over the 768 positions, 12 paired terminal draws per candidate and the same reduced incumbent four-world, two-future search. Intervals are approximate 95% paired intervals grouped by opposing roster. The primary comparison was selected before the test. Secondary comparisons are exploratory and their intervals are nominal.

| Choice | Score | Changed decisions | Change over incumbent, pp (95% interval) |
|---|---:|---:|---:|
| Current search | 74.251% | 0 | Reference |
| Network alone | 72.342% | 369 | −1.910 [−3.390, −0.429] |
| Highest solver probability | 74.273% | 45 | +0.022 [−0.358, +0.401] |
| Expected payoff | 74.132% | 164 | −0.119 [−0.798, +0.559] |
| Equilibrium payoff | 73.861% | 92 | −0.391 [−0.980, +0.198] |
| Worst payoff | 74.262% | 125 | +0.011 [−0.725, +0.747] |
| Previous seven-feature linear | 74.219% | 207 | −0.033 [−0.578, +0.513] |
| Previous equal blend | 74.436% | 37 | +0.184 [−0.215, +0.584] |
| Previous learned blend | 74.316% | 118 | +0.065 [−0.450, +0.581] |
| Rich linear | 74.631% | 203 | +0.380 [−0.286, +1.046] |
| Context pairwise | 74.338% | 308 | +0.087 [−0.714, +0.888] |
| **Nonlinear pairwise (primary)** | **74.566%** | **167** | **+0.315 [−0.210, +0.839]** |

The previous seven-feature and blend comparators were refit from the same four scoring panels, using the earlier method, for an input-matched comparison. The primary nonlinear model beat the seven-feature linear model by +0.347 points (−0.201 to +0.895), the equal blend by +0.130 (−0.311 to +0.571) and learned blend by +0.250 (−0.219 to +0.718). None of those comparisons gives a clear advantage. The four primary panel changes were +0.043, +0.911, −0.174 and +0.477 points.

All test game seeds were distinct from training and from each other. Excluding every public observation hash already seen in training or an earlier probe root left 757 fresh observations. The primary gain remained +0.319 points (−0.213 to +0.852) and rich linear gained +0.385 (−0.291 to +1.062). This suggests repeated hashes do not explain the modest gains.

The primary result is directionally favorable but uncertain. The lower interval includes a small loss, and the point estimate is below one percentage point. These estimates concern a single decision with frozen model-generated terminal continuations, not rated ladder win rate. There is insufficient evidence to advance the reranker to a new higher-budget trial.

## Reproduction and validation

- `.venv/bin/python -m offline.v5_rerank prepare` in a fresh artifact directory fits only the scoring panels, saves `model.json` and freezes probe `choices_*.json`. Running with a model already present is deliberately rejected to preserve the original freeze.
- `.venv/bin/python -m offline.v5_rerank evaluate` verifies training/decision hashes and unchanged pre-terminal rows, then computes `summary.json` from the probe outcomes.
- `.venv/bin/python -m offline.v5_rerank_report` saves `paired_comparisons.json` with direct gains against earlier methods.
- The ranking functions `public_inputs`, `predict` and `decision` accept the public incumbent capture and frozen model for future offline evaluation.

Nine focused tests passed, including input isolation, paired preference learning and roster-grouped fold assignment. Ruff and Git diff checks passed. The tests identified a numeric robustness issue when a world had an integer-valued weight. Explicit float conversion corrects this. All originally frozen decisions and model parameters were archived before refitting, and the exact equality of all coefficients, old validation, 768 choices and final test results was verified after the correction. The original freeze and `float_weight_fix_verification.json` preserve the audit record.

No live files or deployed settings were modified.

## Evaluation at the ladder search budget

Using offline/v5_rerank_ladder.py on the saved V5 scale repeat2 and confirm panels, the same frozen nonlinear model selected 75 different moves out of 384 positions. With 32 fresh paired draws per position (14,688 branches), score rose from 76.06% to 76.86%, a gain of 0.80 percentage points (nominal 95% interval +0.17 to +1.43). Panel gains were +0.99 and +0.60. No measured decision exceeded ten seconds. Replaying the stored matrices reproduced every ranked action and score, and the original strategies matched exactly. The first interval does not adjust for the other methods under investigation. See [final comparison](v5_combined.md) for the independent decision.
