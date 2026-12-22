# Frozen V5 C value accuracy

The network can distinguish strong and weak midgame positions. On this panel its win probabilities were mildly conservative on average, and the probability error for individual positions remains substantial. This experiment evaluates the value output directly from each player's available information.

## Experiment

- Frozen ladder checkpoint `runs/v5_extended/12600000/C/policy_1500000.pt` (SHA-256 `4b6f888b998048ab7985c942c93398278c408a2d82702c1bfa8c99656f3ccbd9`).
- The four `v5_scoring` panels provide 768 saved decisions (192 per panel), spanning turns 2–5, the fixed ladder team and 48 held-out development rosters. Replayed all 768 exact own-seat observations and checked their hashes against the saved roots. The original panel selected positions where its search was available. No search was needed to evaluate the value output.
- Both seats receive separately projected histories, their own rich observations, and their own legal requests. The value is mapped from the training scale [-1, 1] to [0, 1]. Forecasts were stored before generating terminal continuations.
- For each position, used 12 paired simulator seeds and action random streams from the original scoring experiment. Both frozen V5 policies sampled their legal actions through the ordinary autoregressive policy decoder from the root until the true simulator declared the winner. The simulator retains the actual hidden state for generating outcomes, while both actors always receive their own view.
- Compared these 9,216 new policy-sampled runs with the earlier fixed-raw first action runs using exactly the same simulator and action seeds. Every opponent first action matched. On 6,414 repeat pairs where our sampled first action also matched the raw action, all terminal outcomes agreed exactly.

## Results

The Brier score is the mean squared gap between forecast probability and the actual outcome, with a lower score being better. The baseline predicts the average score from all other opposing rosters in the panel, leaving out the roster being scored. That accounts for the ladder team's advantage against this pool. Area under the receiver operating characteristic curve (AUC) measures how often the forecast ranks a winning outcome above a losing one (0.5 is random, 1.0 perfect). Expected calibration error (ECE) is the average absolute difference between predicted and observed score in ten equal-width probability bins, weighted by the count of positions.

| Perspective and continuation | Prediction | Observed | Brier | AUC | ECE |
|---|---:|---:|---:|---:|---:|
| Ladder team, both policies sampled | 68.87% | 70.89% | 0.1468 | 0.824 | 2.85 pp |
| Opponent, both policies sampled | 31.41% | 29.11% | 0.1512 | 0.813 | 3.19 pp |
| Ladder team, own first action fixed at raw top policy | 68.87% | 71.00% | 0.1462 | 0.825 | 3.00 pp |
| Ladder team, unique observations only (767 roots) | 68.86% | 70.86% | 0.1469 | 0.824 | 2.83 pp |

For the primary ladder-team score, the 95% roster-cluster bootstrap interval for Brier was [0.1340, 0.1600], and for AUC it was [0.7991, 0.8482]. The held-out-roster constant recorded Brier 0.2073. V5 improves on that by 0.0605 [0.0483, 0.0740], about 29% of the baseline error. The average forecast bias was −2.01 percentage points [−4.44, +0.48]. The individual-position squared probability error, estimated by multiplying residuals from the two independent halves of the twelve repeats, was 0.0442 [0.0381, 0.0502]. Its square root is about 21 percentage points. That estimate discounts the unavoidable noise of using a small number of terminal games to estimate each position's underlying win chance.

| Forecast bin | Positions | Mean forecast | Terminal score | Terminal 95% interval |
|---|---:|---:|---:|---:|
| 0–10% | 32 | 3.8% | 2.6% | 0.3–5.8% |
| 10–20% | 21 | 15.3% | 21.8% | 9.4–34.5% |
| 20–30% | 18 | 25.3% | 20.8% | 10.8–34.0% |
| 30–40% | 36 | 35.2% | 47.5% | 34.5–60.7% |
| 40–50% | 45 | 44.9% | 54.4% | 45.1–62.8% |
| 50–60% | 80 | 55.2% | 53.5% | 46.4–60.8% |
| 60–70% | 109 | 65.1% | 67.0% | 59.6–74.4% |
| 70–80% | 125 | 75.5% | 76.4% | 71.9–80.7% |
| 80–90% | 121 | 85.1% | 89.7% | 86.4–92.6% |
| 90–100% | 181 | 96.4% | 96.0% | 93.5–98.1% |

| Turn | Positions | Brier | Baseline Brier | AUC |
|---|---:|---:|---:|---:|
| 2 | 192 | 0.177 | 0.198 | 0.706 |
| 3 | 192 | 0.169 | 0.202 | 0.756 |
| 4 | 192 | 0.135 | 0.200 | 0.856 |
| 5 | 192 | 0.107 | 0.227 | 0.919 |

The value becomes more informative later in the game. The independently informed opposing forecasts differ from a perfect complement by 6.64 percentage points on average. Individual seats may have different information about the true position. The paired root error does not imply that a value prediction has the same error after every possible action, nor does the experiment compare action rankings. These are selected development-pool positions against frozen simulated policies. Their continuations differ from human or search-guided ladder play. Some low-probability bins contain few positions and their intervals are wide. Bootstrap intervals for bin comparisons are pointwise, and the fixed held-out-roster baseline predictions are evaluated with the same roster bootstrap weights as V5 predictions. The ECE bootstrap interval describes this estimator and is affected by sampling noise in the bins.

## Reproduction and checks

Run in a new output directory, with CPU threading bounded to one.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m offline.v5_value_audit --out runs/v5_value_audit/repeat --batch 64
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m offline.v5_value_audit_report runs/v5_value_audit/repeat
.venv/bin/pytest -q tests/test_v5_value_audit.py
.venv/bin/ruff check offline/v5_value_audit*.py tests/test_v5_value_audit.py
```

The completed run is in `runs/v5_value_audit/full/`. The prediction artifact stores all per-root forecasts before continuation. The result artifact stores all sampled first actions and terminal outcomes, simulator and action seeds, original paired fixed-raw outcomes, own-view observation hash checks and the frozen source hashes. The summary contains 2,000 whole-opposing-roster bootstrap draws for the main metrics and calibration bins (500 for each individual turn/panel) through percentile intervals. Three focused scoring tests and lint passed.
