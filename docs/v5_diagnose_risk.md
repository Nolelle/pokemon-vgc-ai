# How the assumed opponent response changes our search

The original search puts half the weight on the reply frequencies predicted by V5 and half on an opponent choosing a strong counter to our strategy. That second part is a strategic safeguard, not a forecast of human frequency. It can give a move substantial influence even if V5 assigns it very little probability.

## Within-position comparison

Use the 200 most recent rated games from the 8-versus-24 experiment. Before inspecting outcomes, take the first regular decision and one seeded random later decision if available in every game. This deliberately gives openings more influence than a simple average over turns. Reconstruct only public information and our team through the exact decision cutoff. Use the original checkpoint, history, search seed, and random draw for selecting a move. Confirm state, belief, legal-action and candidate identity against the live trace. Use only rows that reproduce both the ordered live reply list in each world and the actual choice.

Generate the 24-column payoff matrices once. For each sampled world, restrict them to the eight original replies or retain all 24. Renormalize reply priors on each list. Hold our available actions, solver iterations, prior bonus and draws fixed. Re-solve with worst-response weights 0%, 25%, 50%, 75% and 100%. Zero is expected payoff under the policy forecast, with the same action bonus. The current 50% is the reference. Compare how frequently adding replies changes our selected move as a function of this weight.

Separately measure the influence of the extra columns on the wider solve. Aggregate across worlds with the search weights. The effective weight on the extra columns is the weighted mixture of their probability under the forecast and their share in the opponent strategy from the solver. At zero, ignore the solver's opponent strategy since all replies are equally valuable to that solver. This measures decision influence, not the probability of an actual hidden action.

After solving, use the public log to identify observable opponent move/Mega identities and voluntary switches. Use only worlds where both identities are legal and all competing choices are available. Average over compatible target variants (up to eight) and weight worlds by their search weight. Simulate with eight fresh common draws, the observed opening response for this decision and two further policy turns, then use V5's value estimate for unfinished games. Divide the difference in signed values by two to express it on a win-probability scale. Identical actions count as zero. The report resamples games 10,000 times for descriptive intervals. Repeated opponents and selective observability limit generalization. These are model forecasts and cannot establish real counterfactual wins. The separate complete-game comparison tests expected-only versus the reference at width eight.

Run `.venv/bin/python -m offline.v5_diagnose_risk --worker N` for N of 0 and 1, then `.venv/bin/python -m offline.v5_diagnose_risk_report`. The output directory is `runs/v5_diagnose_risk`. No production settings change.

## Results

Of 400 attempted decisions, 399 reproduced the candidate columns, 397 reproduced the actual selected wire and 396 met both conditions. The matched sample includes 198 first turns and 198 later turns. Increasing the opponent cap from 8 to 24 affected choices as follows.

| Worst-response weight | Changes in 396 | Changes on 198 openings | Effective share of extra replies |
| --- | ---: | ---: | ---: |
| 0% | 1 | 1 | 1.0% |
| 25% | 35 | 24 | 14.3% |
| 50% (current) | 70 | 53 | 27.0% |
| 75% | 90 | 61 | 39.7% |
| 100% | 92 | 60 | 51.3% |

At the current setting the extra reply columns received 0.98% of the forecast probability on average but 53.02% of the opposing solver strategy. Their average share in the mixture was 27.0%. These are averages over equally weighted decisions. The single change at zero was outside the 70 changes at the current setting. The safeguard explains why width changed the selected action even though the forecast treated most extra replies as unlikely. It does not prove that the safeguard is too strong.

Among 32 changed decisions compatible with the three-turn evaluation, the wider choice averaged −2.68 percentage points versus original (approximate 95% interval −9.52 to +4.26). The wider choice was better in 11 and worse in 20. The remaining position tied. This diagnostic requires compatible variants across all compared strategies and is more restrictive than the independent pairwise test below.

## Independent simulated finishes

For each contrast, on every matched decision with both public reply identities observed, map the two proposed actions to the legal live request. If the choices differ, sample 16 shared compatible hidden states, target variants and future draws, play the observed opponent reply, and continue with the stochastic public neural policy to a terminal result. Each paired branch uses the same continuation random numbers for both actions and does not use a leaf score to decide the winner. The simulation assumes the same opposing submission and model-driven future play. It is not a record of how a person would have responded in later turns. Matched no-change decisions have zero gain. Different contrasts can use the same decision, so do not sum them into an independent sample.

| Change | Comparable changed decisions | No compatible world | Mean simulated gain on changes | Approximate 95% interval |
| --- | ---: | ---: | ---: | ---: |
| Eight to 24 at current weight | 46 | 2 | +0.14 points | −6.25 to +6.66 |
| Current to expected only at eight | 59 | 10 | +1.59 points | −3.81 to +6.81 |
| Current to expected only at 24 | 59 | 11 | +1.48 points | −3.34 to +6.25 |

Run `.venv/bin/python -m offline.v5_diagnose_risk_terminal` after collecting all 200 source files and repeat with `--verify` to validate stored scores and regenerate the summary. See `runs/v5_diagnose_risk/terminal/summary.json`.

The action switches were real and concentrated at the opening. The terminal estimates do not show that the wider choices improved outcomes, or that removing the safeguard would improve them. The positions with unknown actions or unsupported replies remain a source of selection bias.
