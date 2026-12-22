# Learning a correction to frozen V5 C value predictions

## Experiment design

Train a small additional value head over the existing V5 C board representation. The original network stays frozen. It already has a value head trained on eventual game outcomes, while the preceding audit showed room for improved probability prediction. The correction should reduce the Brier score on new outcomes. Brier score is the average squared gap between the predicted chance and the eventual outcome.

The only training labels are sampled frozen-policy continuations from the earlier value audit (`runs/v5_value_audit/full/results.json`). Replayed both seats separately and reconstructed the 256-component frozen board context and original value logit. Verified their observation hashes and original value outputs. Used the 767 unique root pairs, excluding the repeated observation pair. Both seats' observations are available to training as separate examples with their respective own-seat outcomes. The same correction applies to either seat and never receives the other seat's observation or opponent labels as inputs at inference.

The candidate adds a linear residual to the original value logit. Inputs are the logit and 256-component context after layer normalization. Standardize components using statistics from the training partition. Fit the residual coefficients to binary cross entropy with a ridge penalty, which shrinks the fitted weights. Also fit a scalar-only logit correction as a control. The unrestricted context candidate has 258 trainable coefficients, including an intercept. All fits leave the original value and policy weights unchanged.

Eight-fold validation holds out whole opposing rosters. Each fold trains on the other seven and evaluates the squared prediction error against the mean sampled win fraction. This favors calibration and discrimination jointly. The same root and both seats always stay in one fold. Candidate choices were the original value, scalar correction and a grid of seven ridge penalties (0.01, 0.03, 0.1, 0.3, 1, 3, 10). The smallest cross-validated error chooses the frozen candidate. All candidates use only the earlier value-audit training outcomes.

The confirmation set is all 768 later independent `v5_probe` game positions (seeds 41260000–44260000), at turns 2–5. Forecasts were frozen on reconstructed observations before reading the probe terminal outcome labels or rerunning policy continuations. Evaluate the original and candidate equally on both seats' pre-action forecasts, using the exact same 12 frozen-policy simulated terminal outcomes (9,216 new continuations). Roster-cluster sampling preserves both seats and each repeat together. Also report novelty-filtered results excluding any observation pair if either seat has been seen during training or earlier in the confirmation set. The opposing rosters are the same development pool while the game seeds differ. No final reserved pool or ladder outcomes enter this experiment.

The selected correction is a credible improvement if the paired Brier gain is positive with its 95% opposing-roster-cluster bootstrap lower bound above zero; a useful practical effect should also reach roughly 0.002 absolute Brier (about one percent of the earlier constant baseline). Smaller or uncertain changes are evidence to keep the frozen original. Any later search comparison requires independent action-ranking and game-outcome evaluation.

## Confirmed results

The frozen-context correction reduced probability prediction error consistently on new positions, enough to meet the stated target. The effect is modest and warrants testing whether better position values translate to better move choices.

| Candidate | Grouped validation squared error to observed win fraction |
|---|---:|
| Original | 0.056000 |
| Scalar calibration | 0.056252 |
| Context ridge 0.01 | 0.061712 |
| Context ridge 0.03 | 0.058400 |
| Context ridge 0.1 | 0.056093 |
| Context ridge 0.3 | 0.055092 |
| **Context ridge 1** | **0.055079** |
| Context ridge 3 | 0.055549 |
| Context ridge 10 | 0.055970 |

The selected context candidate is frozen in `runs/v5_value_refine/full/frozen_head.json`. All test estimates below were calculated using 9,216 terminal continuations after completing both seats' frozen forecasts on 768 independent positions. The original opponent action matched on all repeat pairs, and all 6,228 pairs with identical own first actions ended identically as well.

| Forecast | Both-seat Brier | Brier improvement (95% interval) | AUC | Ten-bin calibration error |
|---|---:|---:|---:|---:|
| Frozen original V5 | 0.143284 | Reference | 0.87684 | 1.53 pp |
| Scalar calibration | 0.143279 | 0.000005 [−0.000028, +0.000038] | 0.87684 | 1.63 pp |
| **Context correction** | **0.140939** | **0.002344 [+0.000840, +0.003993]** | **0.88063** | **0.84 pp** |

AUC is the area under the receiver operating characteristic curve, measuring how often a forecast ranks a winning outcome above a losing one. Ten-bin calibration error measures the average probability gap between forecast and observed win frequency across bins. The combined AUC includes both teams' independently scored views and should be compared only with the combined original. The correction improved both ladder-team Brier (0.141418 to 0.140161) and opponent-perspective Brier (0.145149 to 0.141718). The noise-corrected squared error at individual positions moved from 0.044470 to 0.042126. Mean absolute change in forecasts was 1.84 percentage points. The correction's Brier gains were positive on all four panels.

| Turn | Paired both-seat Brier gain | Pointwise 95% interval |
|---|---:|---:|
| 2 | 0.003240 | +0.001294 to +0.005394 |
| 3 | 0.003262 | +0.000818 to +0.006064 |
| 4 | 0.001373 | −0.001103 to +0.003816 |
| 5 | 0.001502 | −0.000824 to +0.004007 |

Removing every confirmation root whose own or opponent observation repeated left 757 novel pairs. The effect remained at 0.002337 [+0.000802, +0.004003]. The correction therefore appears to do more than fit the earlier game's observation patterns. The data still cover one fixed ladder roster and the same 48 development opponents. Absolute win probabilities and errors may differ with a different matchup distribution, a human continuation or a search-guided actor. No move ranking or ladder-strength gain has yet been measured here.

## Offline search integration and checks

The candidate has only 258 fitted coefficients and uses the frozen encoder already called when computing search values. Use the scoped adapter to install it temporarily on the matching checkpoint.

```python
from offline.v5_value_refine_adapter import load_refinement, refined_value

head = load_refinement("runs/v5_value_refine/full/frozen_head.json")
with refined_value(model, head):
    # Run the existing offline search with its usual fixed budget.
    ...
```

A smoke check with the actual checkpoint reproduced both seats' stored refined values to within 0.000001 of forecast probability. Before and during the override their top-four policy joint actions and probabilities matched exactly. After the override the original values were restored exactly. This uses the normal `value_from_context` function called during both raw inference and batched search leaf evaluation. The policy decoder itself does not change. The correction is a candidate for a fresh matched search-outcome experiment before deciding on deployment.

```sh
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m offline.v5_value_refine --out runs/v5_value_refine/repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/python -m offline.v5_value_refine_report runs/v5_value_refine/repeat
OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 .venv/bin/pytest -q tests/test_v5_value_refine.py
.venv/bin/ruff check offline/v5_value_refine*.py tests/test_v5_value_refine.py
```

Four focused tests and lint passed. The first run halted safely when the batch-size floating-point consistency check found a difference of 0.000000215. The tolerance was aligned with the existing 0.000001 feature replay check and the complete rerun reproduced the frozen training coefficients exactly. The successful output took 92.1 seconds on the single-thread setting. No existing source or live configuration files were edited.

## Subsequent decision test

The [search study](v5_scale.md) tested this head inside two-turn search. At 10 scenarios and four draws, the first 192 positions gained 0.15 percentage points. Another 384 independent games yielded −0.016 points (approximate 95% interval −0.133 to +0.101). Retain the original value head for play. The correction remains useful as a forecasting candidate.
