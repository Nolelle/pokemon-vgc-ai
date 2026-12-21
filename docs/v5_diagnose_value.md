# Frozen V5 C value forecast accuracy on realized games

The original and 24-reply search arms use identical V5 C weights. Does the raw network value predict the game's eventual result on the public observations those arms actually encountered? It does overall, with almost identical accuracy between the two arms. Its opening forecasts are substantially weaker and its calibration shifts between rated and reconstructed offline games. This audit alone cannot establish how accurately the value orders alternative choices inside search.

## Inputs and information boundary

Use all 200 rated games from `runs/ladder-v5-coverage` (100 original eight-reply and 100 wider 24-reply). For every saved move or forced-switch request, feed only the raw player-visible Showdown message prefix through the existing `pikapro.rl.ChannelSession`, alongside the existing `ContextOrder` public-history encoder. Confirm the recorded request is actionable and unfinished, verify its decision trace and the live history-presence flag, and reject any `win` or `tie` message before the request cutoff. The model receives its exact own packed team and visible public opponent information. Convert the frozen V5 C value from −1…+1 to a 0…1 win-point forecast `(value + 1)/2`. The eventual outcome enters only the retrospective scoring step.

For the offline comparison, independently replay the 192 completed original-versus-24 games on the rebuilt 96-pair panel. Verify the exact own-seat observation hash, the public history and legal request, the legality of every submitted choice and the final public-log hash/outcome. Use the same V5 public-policy observation and history as the offline player's decisions. This covers the 59 sampled opposing rosters and three fixed opponent policy styles. No simulator branches, new games or training were needed.

The primary sample uses the first regular move request on each turn. There were no repeated regular requests in this sample. Report forced switches separately. Exclude preview and all terminal observations. To show how much easy late-game information drives the score, separate opening, turns 2–3, 4–5, and 6+, and re-score after dropping each game's last two regular requests. This last comparison conditions retrospectively on game length, so its purpose is sensitivity analysis. All decisions within one game share a final-outcome label. Weight each selected game equally within each analysis so long games cannot dominate the estimate. Approximate 95% bootstrap confidence intervals group all games of the same rated opponent account or offline base-species roster, retaining within-game and repeated-match dependence.

Metrics include Brier score (the mean squared difference between the predicted win-point probability and eventual result, lower is better; an always-50% forecast scores 0.25 with binary results), negative log likelihood, and area under the receiver operating characteristic curve (AUC, probability a random winning decision context receives a higher forecast than a losing context; 0.5 = chance, 1 = perfect rank discrimination among these realized contexts). The two simple benchmarks are an always-50% forecast and a leave-one-cluster-out empirical win-rate forecast. A public remaining-HP benchmark divides our total remaining health by both sides' total remaining health, assuming each unrevealed opponent's brought Pokémon is still healthy. It uses only the same public observation and is a descriptive benchmark rather than a calibrated model.

## Results

All 3,334 decision prefixes replayed successfully, including 1,432 regular rated requests, 336 rated forced switches, 1,303 regular offline requests and 263 offline forced switches. There are 200 rated games across 38 opponent-account clusters and 192 offline games across 59 roster clusters.

| Dataset and search | Regular requests | Mean forecast | Actual game win rate | Brier | AUC |
|---|---:|---:|---:|---:|---:|
| Rated original | 736 | 57.3% | 55.0% | 0.153 | 0.858 |
| Rated 24 replies | 696 | 52.7% | 47.0% | 0.153 | 0.862 |
| Offline original | 645 | 66.1% | 76.0% | 0.118 | 0.894 |
| Offline 24 replies | 658 | 63.5% | 68.8% | 0.119 | 0.897 |

Across both rated arms, the Brier difference between wider and original is +0.00024, with opponent-clustered 95% interval [−0.0210, +0.0194]. The AUC difference is +0.0035 [−0.0345,+0.0433]. Offline, the Brier difference is +0.0012 [−0.0292,+0.0258]. There is no established deterioration in this realized-outcome value accuracy specifically under the wider search arm.

On pooled rated games, the mean forecast exceeds the observed score by 4.0 percentage points, with approximate 95% interval [−0.8,+8.2]. On offline games it is 7.6 points lower [−12.8,−2.5]. For example, rated value forecasts in the 60–80% bin average 70.0% with 60.8% realized wins, whereas offline forecasts in that bin average 68.8% with 82.9% realized wins. This change in calibration occurs between different playing populations and trajectory policies. It does not establish a fixed universal correction to the model's predictions.

| Request timing (both arms) | Rated Brier | Rated AUC | Offline Brier | Offline AUC |
|---|---:|---:|---:|---:|
| Turn 1 | 0.237 | 0.636 | 0.209 | 0.674 |
| Turns 2–3 | 0.211 | 0.732 | 0.157 | 0.804 |
| Turns 4–5 | 0.140 | 0.883 | 0.088 | 0.939 |
| Turn 6 and later | 0.068 | 0.969 | 0.058 | 0.979 |
| Excluding last two regular requests | 0.202 | 0.759 | 0.157 | 0.816 |
| All regular requests | 0.153 | 0.861 | 0.119 | 0.895 |

Late decisions genuinely contain more outcome-relevant evidence. Even excluding the last two requests, the raw rated value's Brier score is 0.0303 below the public HP benchmark, with cluster interval [−0.0423, −0.0137]. Across all rated regular requests the advantage over public HP is 0.0464 [−0.0566,−0.0324]. On rated turn one alone the Brier improvement over a 50% forecast is 0.01285 [−0.0102,+0.0322] when expressed as benchmark minus model; it is inconclusive. Opening AUC is 0.636 [0.541,0.724], indicating some discrimination despite uncertain probability accuracy. On the offline population the constant empirical baseline already has an advantage due to the high observed win frequency, and the model underestimates that advantage at opening.

## Limits and engineering consequence

These are forecasts of the result under the particular actions and random outcomes that actually occurred, with search and opponent behavior determining the trajectory. The V5 raw head was trained in self-play and the rated trajectories are not drawn from that training's original continuation distribution. A value forecast can discriminate positions on realized games while still ranking counterfactual actions poorly. It has no observed outcome for legal alternative actions that were never submitted. The current audit therefore cannot isolate whether inaccurate action ranking, the distribution of opponent replies, the simulator's hidden-set beliefs, or another component explains the wider arm's lower win rate. In particular, comparing realized game-level Brier scores across arms is not a matched comparison of predicted action values on identical roots. The independent branch-based action ranking experiments are needed for that question.

## Reproduction

```sh
.venv/bin/python -m offline.v5_diagnose_value
.venv/bin/python -m offline.v5_diagnose_value --verify
.venv/bin/python -m offline.v5_diagnose_value_report
.venv/bin/pytest -q tests/test_v5_diagnose_value.py
```

The audit's `rows.json`, `summary.json`, `contrasts.json`, source hashes and verification output are in `runs/v5_diagnose_value`. Verification reconstructs every saved prefix and terminal outcome and re-executes all raw model predictions and primary statistics. All three focused tests and Ruff passed. No public games, source changes to the player or model training occurred.
