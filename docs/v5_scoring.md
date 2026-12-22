# Choosing moves by expected payoff

## Plan before collecting fresh games

On four new panels (seeds 31260000, 32260000, 33260000, 34260000), choose the legal mapped row with highest expected payoff under the public opponent prior, averaged over search worlds. Keep existing own-action penalties. Break ties by original row order and use the incumbent fallback if no row maps. The old 192 positions were used for selecting this idea and are excluded. Use only incumbent matrices. Compare against the actual sampled incumbent choice using the same 12 terminal draws per position. Weight each position equally and group uncertainty by opposing roster across all panels. Require at least one percentage point gain and the approximate 95% lower bound above zero to recommend a larger live-budget offline test. No deployment.

Compare highest equilibrium payoff to separate changing the opponent assumptions from simply removing sampling. Also compare against worst reply, raw policy and the incumbent's full probability distribution. Secondary comparisons are exploratory. These are fresh games with the same 48 development rosters, model and reduced search budget as the [midgame study](v5_midgame.md).

Also test the highest solver probability directly to isolate sampling. For an exploratory learned score, fit a linear model to within-position differences in win rate on the old panel, leaving out the corresponding opponent roster for every prediction. Inputs are expected, equilibrium and worst payoff, payoff variation across worlds and replies, solver probability and agreement with the original network. Use equal position weights and ordinary least squares. Freeze these choices using the pre-outcome files. Use no opponent private data, future replies or terminal outcomes from the new panels for decisions.

## Verified results

Keep the current search. In 768 fresh games at turns 2–5 we compared 48,660 simulated continuations. All decisions were frozen from public search records before terminal results were saved. The main rule changed 198 decisions. Of these, 66 improved, 63 worsened and 69 tied over the 12 paired draws. Its gains by panel were +0.22, −0.26, +1.52 and −0.65 percentage points. It missed the threshold. The interval still permits a small loss or a gain of about one point.

| Choice | Score | Change from current in points (approximate 95% interval) |
|---|---:|---:|
| Network alone | 71.00% | −3.60 [−4.99, −2.21] |
| Current search | 74.60% | Reference |
| Highest solver probability | 74.52% | −0.08 [−0.48, +0.32] |
| Expected payoff | 74.80% | +0.21 [−0.65, +1.06] |
| Highest equilibrium payoff | 74.85% | +0.25 [−0.40, +0.90] |
| Worst reply | 74.26% | −0.34 [−1.15, +0.48] |
| Linear model | 74.38% | −0.22 [−1.31, +0.87] |
| Full solver distribution | 74.36% | −0.24 [−0.64, +0.17] |

Changes use unrounded scores. The distribution row averages outcomes by probability. The current search samples only in close decisions. All 960 old and new game seeds were distinct. Excluding two observations previously seen and one repeated new observation left 765 and gave +0.21 [−0.65, +1.06] for expected payoff. Results apply to single decisions against frozen simulated opponents with four hypothetical worlds and two draws, not whole-game ladder performance.

Next test the underlying estimates by comparing short search against deeper public simulations on matched moves. Reordering the same estimates did not yield a reliable improvement.

## Reproduction

For each listed seed run `.venv/bin/python -m offline.v5_midgame --seed SEED --out runs/v5_scoring/SEED` in a fresh directory. Run `.venv/bin/python -m offline.v5_scoring --wait` alongside collection to freeze decisions. After collection run `.venv/bin/python -m offline.v5_midgame_report runs/v5_scoring/SEED` for each panel to verify and replay, then `.venv/bin/python -m offline.v5_scoring` to check the frozen choices and produce runs/v5_scoring/summary.json and report.md. The additional unique-observation check in unique.json uses measure on the first occurrence of each new obs_sha256 in seed order, excluding all observations in runs/v5_midgame/full/roots.json.
