# V5 C opponent switch forecasting study

The frozen V5 C network contains real information about opponent switches,
but its probabilities are poorly calibrated for the saved ladder sample.
A small second-stage model improves probability scoring on opponents held
out of fitting. Its improvement in switch classification is still uncertain.
There is no evidence here that adding it to search would increase win rate.

## Study design

```sh
.venv/bin/python -m offline.v5_switch_study
.venv/bin/python -m pytest tests/test_v5_switch_study.py -q
```

The analyzer reconstructs the frozen 1.5M-game V5 C head across the 300
saved V4 search, V5 C policy and V5 C search battles (100 per arm). The
100 V4 forecasts are hypothetical retrospective V5 evaluations from the
same public inputs. In a few regular V5 requests with recorded fallbacks,
we likewise reconstruct the hypothetical frozen forecast.

Each row is produced from its original player-visible message prefix and
decision snapshot. The existing replay audit separately verifies identity,
trace decisions and public replay execution. Only occupied active slots
with unambiguous observed moves or early voluntary switches contribute
labels. Ambiguous actions and empty slots are excluded. The binary switch
probability is the frozen three-class switch probability renormalized over
move and switch, since these slots are occupied. We do not infer submitted
targets, prevented actions or unrevealed opponent sets.

The result contains 4,461 occupied-slot forecasts, of which 3,777 had
scorable labels, including 360 switches (9.53%). The 684 remaining labels
were ambiguous. There were 90 distinct opponent usernames after normalizing
Showdown-style IDs.

Five folds were assigned without using outcomes, keeping all slots and games
from each opponent in the same fold. Each model and decision threshold were
trained on the other four folds and evaluated on the held-out opponents.
The seed is 20261218. The two logistic models use L2 regularization 0.01
and feature standardization fitted only on training rows.

The following methods were compared.

- Frozen head with a 0.5 switch threshold.
- Frozen head with the threshold chosen to maximize switch F1 (the harmonic
  mean of switch precision and recall) on training opponents.
- Logistic recalibration of the frozen switch log odds using training data.
- Logistic model using frozen switch log odds plus 16 generic features from
  the recorded decision state. These include active Pokémon HP fractions,
  available bench count, current status and boosts, Protect counter, turn,
  possible same-type offensive type pressure, and side-condition counts.
- Training-fold switch frequency, a probabilistic baseline.

No identity of the opponent, species, move, team, checkpoint arm or future
battle outcome was included as a predictor. Type effectiveness uses the
Champions type chart. The pressure features are type-based proxies and
do not represent predicted damage.

## Diagnosis

Only 72 of 360 observed switches crossed the frozen 0.5 threshold, while
104 observed moves were incorrectly classified as switches. The head can
represent switch scarcity when there is no available bench: 890 such
occupied-slot labels contained zero switches and its mean predicted
probability was below 0.002%.

When a switch is possible, the raw head tends to assign overly extreme
probabilities. In the lowest bin, switches occurred about five times as
often as forecast. High predictions also substantially overestimated the
observed switch frequency.

| Frozen switch probability bin | Labels | Mean forecast | Observed switch rate |
|---|---:|---:|---:|
| 0–5% | 2,663 | 0.81% | 3.79% |
| 5–10% | 289 | 7.23% | 13.15% |
| 10–20% | 311 | 14.32% | 17.36% |
| 20–35% | 219 | 26.24% | 25.57% |
| 35–50% | 119 | 41.82% | 32.77% |
| 50–75% | 124 | 60.91% | 41.13% |
| 75–100% | 52 | 82.75% | 40.38% |

The observed switch rate for one possible bench member was 9.75% (108/1108),
and for two members was 14.17% (252/1779). Under strong incoming same-type
type pressure (a maximum 2× or greater type multiplier), 214 of 1771
scorable slots switched (12.1%). Under neutral to less than 2× pressure,
133/1747 switched (7.6%). HP alone does not explain the decision: rates
were 15.8% below 25% HP and 8.4% at 75–100% HP. These are retrospective
associations and do not establish a reason for any individual switch.

## Out-of-fold results

Switch precision is the fraction of predicted switches that were observed
switches, and recall is the fraction of observed switches the model found.
Higher F1 is better. Negative log likelihood (NLL) and binary Brier loss
measure probability error and are better when lower.

| Method | Precision | Recall | Switch F1 | Accuracy | NLL | Brier |
|---|---:|---:|---:|---:|---:|---:|
| Frozen, threshold 0.5 | 40.9% | 20.0% | .269 | 89.6% | .2917 | .0803 |
| Frozen, tuned threshold | 30.3% | 49.4% | .376 | 84.3% | .2917 | .0803 |
| Logistic recalibration | 30.3% | 49.4% | .376 | 84.3% | .2582 | .0763 |
| Public features | 38.4% | 41.7% | .399 | 88.1% | .2483 | .0728 |
| Fold frequency | 0% | 0% | 0 | 90.5% | .3150 | .0863 |

The tuned frozen thresholds ranged from 0.132 to 0.206. This improves
recall at substantial cost in false positives. Simple recalibration
permits the same ordering and classifications while improving NLL.
The public-feature model predicts 150 true switches and 241 false positives,
compared with 178 true switches and 409 false positives for the tuned
frozen head. This trades 28 fewer correct switches for 168 fewer false
positives.

The results also persist on the 200 V5 arms specifically, using the same
opponent-disjoint predictions from the full 300-game folds.

| Method | Precision | Recall | F1 | NLL | Brier |
|---|---:|---:|---:|---:|---:|
| Frozen 0.5 | 38.3% | 19.8% | .261 | .3057 | .0843 |
| Tuned frozen | 30.2% | 53.2% | .385 | .3057 | .0843 |
| Logistic recalibration | 30.2% | 53.2% | .385 | .2675 | .0792 |
| Public features | 38.3% | 44.4% | .411 | .2551 | .0749 |

The V5 arms comprise 2,509 labeled slots. On the V5 policy arm alone,
public features reduced NLL from .3034 to .2658 but F1 decreased from
the tuned baseline's .410 to .394. On the V5 search arm, NLL fell from
.3079 to .2448 and F1 increased from .360 to .429. These arm subsets
are not independent comparisons of playing strength.

### Uncertainty

The paired 95% intervals below use 1,000 bootstrap resamples of complete
opponents, preserving the clustering of their slots and battles. They
measure variation in the held-out comparisons with the fitted models
fixed. They do not include full uncertainty from refitting each fold.

| Public-feature model minus | F1 change interval | NLL change interval | Brier change interval |
|---|---:|---:|---:|
| Tuned frozen threshold | [-.020, +.062] | [-.0665, -.0216] | [-.0136, -.00175] |
| Logistic recalibration | [-.025, +.060] | [-.0172, -.00045] | [-.00552, -.00086] |

Both probability losses favor public features in these held-out predictions.
A robust improvement in switch classification F1 has not been established.
The frozen head's labels are public executed actions; our inability to observe
some submitted actions can affect the measured switch rate and calibration.
The opponent set spans only these sessions and may include related accounts.

## Recommended next experiment

Use the public-feature probability as a candidate reply-prior adjustment in
offline public-information search and compare against frozen, recalibrated,
and unchanged-search controls. Keep the frozen policy and sampled worlds
fixed. Examine reply coverage and resulting search decisions with independent
opponents and then measure paired offline gameplay results before any live
change. The current study is useful as probability calibration evidence
but cannot itself establish the change's effect on battle strength.

Machine-readable results are saved in `runs/v5_switch_study/report.json`,
with per-slot forecasts, public feature vectors and out-of-fold predictions
in `runs/v5_switch_study/rows.json`.
