# Diagnostic 1 — opponent reply probability calibration

The latest 200 rated games confirm a substantial confidence error in the opponent action probabilities used by matrix search. The policy frequently gives almost all probability to a single joint reply, even when the human opponent's actual move is already among the searched candidates. Flattening the probabilities improves prediction strongly on unseen games. This establishes a probability-model problem. Any change in playing strength needs a separate controlled search comparison.

## Matched public reconstruction

The untouched test consists of the 100 eight-column and 100 24-column games in `runs/ladder-v5-coverage`. Rebuild each recorded move request from the player-side message prefix with the frozen V5 C checkpoint, `V5RustExactMirror` and `ContextOrder`. The ranking-only capture runs production `search_public_rust` through its actual legal filtering and root fork submissions, stopping before rollout. It uses the recorded effective opponent width, world budget and prior cutoff. The simulator seed and number of random futures cannot change this root ranking.

Of 1,432 move requests, 1,431 strictly aligned with the live state, legal-action and belief fingerprints. Their 13,804 searched worlds matched the live world weights, ordered own and opponent candidates, and eight-column baseline wires and semantic signatures. Every captured candidate was present in its reconstructed engine legal request. One 24-column decision was excluded under the strict ordered-equality check. On separate inspection its own candidates matched exactly and world nine contained the same 24 opponent orders with columns 22 and 23 swapped. CPU inference reconstructs the prior values with the same code and weights as live MPS (Metal Performance Shaders) inference. Historical MPS probability tensors were not recorded and cannot be recovered bit-for-bit.

For each aligned world, the raw pre-solver prior is the policy probability of each selected legal joint order floored at 10⁻⁹, then normalized over that world's selected columns, matching production. Sum target variants that share move identity and Mega flag or base switch destination, then average over the same normalized world weights used by the solver. Also retain the eight-column and full fetched-24 distributions from the same root. Their candidate support reveals how much probability improvement can arise from wider coverage alone.

Human execution labels are read only after all candidate predictions for that game have been captured. An observable slot may be a move, switch or pass. Unknown slots are marginalized. Labels do not establish submitted target choices or the identity of a prevented, undisclosed move. There are 1,406 roots with at least one observable slot, including 1,001 complete joint identities. All accounts are reported, with a separate 148-game subset whose opponent names do not contain `bot`. Account names cannot establish whether play is human or automated.

## Frozen calibration

Fit an exponent on the earlier 470 games' captured public rankings, independently for eight and 24 columns. Only the 369 games with opponent names excluding `bot` contribute training data (2,823 labelled roots). None of the 200 latest games enters fitting. Within each selected world, the calibrated probability is proportional to the original prior raised to the exponent. Zero produces uniform joint-column probabilities, one preserves the policy. Minimize negative log likelihood (NLL) over compatible observed identities on supported training roots, using a fixed 0.025-spaced grid from zero through two and a 0.003 ridge penalty toward one. The fitting and evaluation steps record input hashes.

The fitted exponents are **0.10 for eight columns** and **0.15 for 24 columns**. Training support comprises 2,237 and 2,586 roots respectively. The same three distributions are evaluated on the held-out test: original policy, uniform columns and frozen calibrated policy. These change the probability weighting only. The searched reply lists and hidden-world weights remain fixed.

## Held-out probability quality

NLL is the negative logarithm of probability assigned to the observed execution. Brier loss is the squared error of the probability distribution (joint or slot identity), or the binary switch indicator. Smaller is better. All-root NLL uses a common 10⁻¹² floor for identities outside every selected world. Supported NLL measures the weighting error when a compatible candidate exists. Intervals below cluster by game, keeping repeats within a game together.

| Actual searched columns, all accounts | Raw | Uniform | Calibrated |
|---|---:|---:|---:|
| All-root NLL | 7.136 | 5.710 | 5.643 |
| Supported NLL | 3.698 | 2.033 | 1.954 |
| Complete-joint Brier | 1.131 | 0.916 | 0.899 |
| Slot-identity Brier | 0.808 | 0.683 | 0.672 |
| Switch Brier | 0.101 | 0.074 | 0.079 |

The calibrated all-root NLL changes by −1.493 (approximate 95% game-clustered interval −1.700 to −1.287). Its supported NLL changes by −1.744 (−1.982 to −1.506), complete-joint Brier by −0.232 (−0.266 to −0.197), and switch Brier by −0.022 (−0.029 to −0.015). The eight-column arm alone improves NLL by −1.173 (−1.391 to −0.956). The 24-column arm improves by −1.834 (−2.177 to −1.491). The non-bot-named subset confirms the NLL gain, −1.557 (−1.810 to −1.303), across 1,035 roots from 148 games.

Calibration also improves all-root NLL by 0.067 versus uniform columns (paired difference −0.067, −0.093 to −0.041). Some original ranking information remains predictive after flattening.

The raw top joint-identity confidence is poorly calibrated. Across all 1,001 complete labels, 326 predictions fall above 80% confidence. They average 91.6% confidence yet are correct 32.5% of the time (game-clustered interval 25.9% to 39.2%). The 281 predictions in the 60–80% range average 70.3% confidence and are correct 21.7% of the time. The calibrated predictions concentrate in lower-confidence bins.

Among the 273 high-confidence predictions where the observed tuple was already covered, mean confidence is still 92.0% and actual accuracy is 38.8% (31.5% to 46.2%). Inadequate candidate coverage alone therefore cannot explain the confidence error.

| Complete-joint confidence bin | Raw count | Raw mean confidence | Raw accuracy | Calibrated count | Calibrated mean confidence | Calibrated accuracy |
|---|---:|---:|---:|---:|---:|---:|
| Below 20% | 14 | 12.8% | 7.1% | 327 | 15.3% | 14.7% |
| 20–40% | 130 | 32.6% | 14.6% | 544 | 28.7% | 21.7% |
| 40–60% | 250 | 50.0% | 20.4% | 116 | 46.2% | 38.8% |
| 60–80% | 281 | 70.3% | 21.7% | 11 | 67.6% | 90.9% |
| 80–100% | 326 | 91.6% | 32.5% | 3 | 86.5% | 66.7% |

Switch probabilities have the same confidence problem even though the aggregate predicted switch rate is close to the observed rate. Across 2,221 observed move/switch slots, 189 switch (8.5%). Raw mean switch probability is 9.6%. In the raw ≥80% switch bin (117 slots), predicted probability is 96.2% and actual switch rate is 27.4%. In the <5% bin (1,788 slots), predicted probability is 0.2% and actual switch rate is 4.3%. Uniform columns outperform both raw and calibrated policy on switch Brier, suggesting that a joint temperature alone does not fully calibrate the switching margin.

## Missing coverage and probability weighting

| Observable identity | All labelled | Legal in a world | Fetched in a world | Selected in a world |
|---|---:|---:|---:|---:|
| Complete joint | 1,001 | 915 | 876 | 814 |
| Move including Mega flag | 2,032 | 1,942 | 1,938 | 1,899 |
| Switch destination | 189 | 179 | 174 | 164 |

The 187 complete tuples missing from actually selected columns comprise 86 with no compatible legal world, 39 legal somewhere but absent from the fetch, and 62 fetched somewhere but omitted from the selected list. A temperature cannot repair these missing identities. On the identical 1,001 roots, using all 24 fetched replies increases complete-joint support from 751 to 876. Raw all-root NLL decreases by 1.529 (game-clustered interval −1.788 to −1.270 for 24 minus eight). On roots supported by both widths it decreases by only 0.077 (−0.102 to −0.052). The wider coverage mostly solves whether an observed action had any probability at all. Flattening the prior solves a separate problem of how much probability supported actions receive.

The 125 complete identities newly admitted by width 24 receive mean raw probability of just **0.079%**, with a median of 0.00038%. The raw prior assigns 122 of the 125 less than 1%. After applying the earlier-fitted temperature, their mean is 2.08%, median 1.62%, and 41 remain under 1%. The 26 newly covered switch destinations all have raw probability below 1% (median 0.000086%) and their calibrated mean is 1.20%. The eight-to-24 coverage gain is therefore accompanied by extremely low prior weight on many newly covered actions. This matters for the prior-weighted expected-payoff term of the matrix solver, which also has a separate worst-response term.

## Reproduce and next decision

```
.venv/bin/python -m offline.v5_diagnose_priors
.venv/bin/python -m offline.v5_diagnose_priors_report
.venv/bin/pytest -q tests/test_v5_diagnose_priors.py
```

The first command writes one verified capture per held-out game under `runs/v5_diagnose_priors/test`, preserving the input fingerprint plan. The second fits on the earlier records before reading the test distribution, then writes `fit.json` and `summary.json` with per-arm coverage, switch and identity scores, confidence bins and paired game-clustered intervals. Keep the latest 200 games as a frozen diagnostic panel. A candidate search experiment should hold own actions, opponent candidates, sampled worlds and simulation draws fixed while varying only the solver's opponent prior, with the calibrated exponent and uniform columns as preregistered alternatives. The worst-case strategy component and future on-policy rollouts need their own evaluation. No games were played and no live source was changed for this diagnostic.
