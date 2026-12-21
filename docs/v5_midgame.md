# V5 C matched public midgame reply study

The earlier ladder replay analysis found that widening the opponent's eight-column reply shortlist to include more kinds of moves and switch destinations improved observable joint action coverage from 435 of 601 to 467 of 601 decisions. Most gains occurred after turn one. The matched opening experiment found no gain in terminal score. This study compares the effect of the proposed reply selection and switch calibration on later-turn decisions.

## Design

Freeze the original ladder V5 C checkpoint and its packed ladder team. Use the expanded development pool of 48 opposing rosters, disjoint from the existing V5 training roster split. The final holdout is reserved. Collect four independent stochastic frozen-policy games per opposing roster, targeting simultaneous move requests on turns 2, 3, 4 and 5 with balanced seats. If a game finishes before its target, try a new pre-seeded source game. Eligible roots are frozen before any terminal branches are sampled. The design compares choices on model-generated midgame positions and represents games reaching the intended turns.

At each root compute the actual V5 policy preference using the same top-four joint decoder as the live runner. Then compare four versions of the original matrix search.

- Incumbent, with its existing eight-column opponent selector.
- Top-24 diversity selector from the reply-coverage study, retaining the first two prior-ranked choices and adding new slot-specific move or switch identities up to the same limit.
- Frozen-head switch reserve, with the cutoff fitted for F1 on the saved human switch labels. At most one missing predicted switch in the opponent shortlist is inserted, replacing its last column with the highest-ranked fetched pair containing that switch. If both slots qualify, use the higher forecast.
- Public-feature switch reserve, using the same insertion rule and the logistic regression from the switch study. Fit the model and its cutoff on the 3,777 labeled occupied opponent slots across 90 human opponents. The offline simulated opponents are disjoint from these human opponent identities. The features and forecast are reconstructed from the current player-visible snapshot and frozen network's opponent head, prior to any future action. Human training and model-generated evaluation have different action distributions.

The comparison holds the actual search mechanics, own candidate rows, hypothetical opponent worlds, 24-pair fetch, candidate budget, opponent action priors, future random seeds, two-turn transition depth, and later rollout policy constant. Each search uses four worlds, eight choices per side, two simulator draws and 2,000 solver iterations. The opponent-only intervention is an isolated offline rank wrapper. If the requested opponent column list is exactly the incumbent list in every world, reuse the incumbent result. The original ladder used ten worlds and four future draws, so this is a smaller fixed budget. Search still sees only the public opponent hypotheses and the player's own information.

Save the solver's actual candidate rows, columns, weights, priors, opponent mixture, and regularized payoff matrices. Compare each selected choice and every distinct legally mapped candidate row against independent win outcomes using 12 paired continuations. Each repeat samples the opponent's actual root reply once using that opponent's own frozen-policy observation before any candidate action is applied. All candidates share that reply, simulator root seed and later seat/request-indexed action draws. Later play uses the same frozen stochastic V5 actor. Opponent private information is permitted on its own branch policy only. The actual opponent reply identities are recovered afterward for assessing coverage, without entering public search or the forecast.

The primary endpoint is paired terminal win-point change versus incumbent, grouped by opposing roster for approximate 95% confidence intervals. Secondary checks include root-level joint response coverage, switch-destination coverage, frozen and public forecast losses against the simulated opponent responses, agreement of search row-value preferences with independent terminal outcome preferences, the terminal gain from the search soft action distribution (a distillation target diagnostic), and a held-out-half hindsight chooser that estimates candidate-set headroom using independent terminal draws. The hindsight chooser is a diagnostic that has access to terminal outcomes unavailable to a playing policy.

The saved pre-terminal root file is independently compared with the completed evidence. Reconstruct the root games exclusively from their predecision actions, recheck observations, raw choices and forecasts, then verify the randomized schedules and every solver row value from its recorded matrices. Tests perturb an unrevealed opponent move while preserving both observed midgame prefixes; observations, calibrated forecasts and search choices remain equal. Another check reverses candidate order and verifies paired outcomes and random draws are identical. No gameplay or training source changes are involved.

## Reproduction

```sh
.venv/bin/python -m offline.v5_midgame --out runs/v5_midgame/full
.venv/bin/python -m offline.v5_midgame_report runs/v5_midgame/full
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q tests/test_v5_midgame.py
```

Runs use CPU only and enforce all three readiness gates. The full run saves a source-hashed plan, pre-terminal roots with matrices, independent terminal results and verified summary. Its outcomes describe frozen-policy model-versus-model midgame interventions under public search, and the useful actions of unknown human opponents remain uncertain.

### Supplementary probability-weighting control

The reserve-only selector changed very few selected own actions across the 192 frozen public roots. Before the terminal results file existed, an exploratory scoring control was declared and bound to the hash of `roots.json` in `prior_intervention_plan.json`. It reuses the actual incumbent payoff matrices and every eight-column list. It introduces no new simulation or model fitting. For each represented opponent slot with both switch and move columns, reweight the existing conditional prior by the ratio of forecast class probability to its current prior class mass. Compute each slot's ratios from the unchanged joint prior, multiply the ratios for both slots, and renormalize. The method cannot introduce an absent action class. Correlations between slots may keep the resulting marginals from matching the forecast exactly. Compare frozen-head and public-feature forecast probabilities under this identical rule using the original matrix solver, shared sampled root draw and all previously scheduled terminal repeats. This tests probability weighting with fixed candidate coverage, distinct from reserving one reply column.

The control independently reproduces every incumbent solver distribution on the saved matrices. It writes the adjusted choices from the pre-terminal root file before evaluating any terminal outcome. Reproduce with `.venv/bin/python -m offline.v5_midgame_priors runs/v5_midgame/full` followed by the same command with `--evaluate`.

## Verified results

All 192 roots completed, with 48 each on turns 2–5 and 11 early-ended source attempts retried. Each root had 12 independent terminal draws across its mapped candidates. The study simulated 12,456 distinct terminal branches. The verified artifacts are in `runs/v5_midgame/full/`. Root selection took 477.6 seconds and terminal continuations took 122.6 seconds on the CPU. Eight sampled unwrapped incumbent searches reproduced the captured incumbent distributions and choices exactly. Every root's original public observation, forecast and raw choice was reproduced from its predecision trace. All search variants retained the same own action list, and none had a mapping fallback.

| Choice method | Score | Change vs incumbent (percentage points, approximate 95% interval) | Own decisions changed |
|---|---:|---:|---:|
| Raw policy | 73.13% | — | — |
| Incumbent search | 75.43% | — | — |
| Top-24 opponent diversity | 74.70% | −0.74 [−2.15, +0.68] | 29/192 |
| Frozen forecast reserve | 75.30% | −0.13 [−0.39, +0.12] | 1/192 |
| Public forecast reserve | 75.30% | −0.13 [−0.39, +0.12] | 1/192 |
| Frozen forecast prior weighting (exploratory) | 75.35% | −0.09 [−0.45, +0.28] | 8/192 |
| Public forecast prior weighting (exploratory) | 75.48% | +0.04 [−0.37, +0.46] | 9/192 |

The incumbent's isolated search gain over raw policy was +2.30 points (−0.82 to +5.42). Diversity changed opponent columns in 724 sampled worlds, widened model-opponent switch identity coverage from 247 to 253 of 271 sampled switch actions, and reduced full joint reply coverage from 86.02% to 84.07% (paired change −1.95 points, −3.62 to −0.29). The frozen/public reserve rules changed only 33/34 world shortlist instances and each changed the same single selected own decision. That decision scored 25 points lower in 12 repeats. Most positions supplied no change to measure. Probability weighting changed the priors in 282 sampled worlds for each forecast and found no reliable outcome improvement. Public weighting scored 0.13 points over frozen weighting (−0.058 to +0.319). The supplemental solver recheck matched every incumbent distribution exactly before joining the terminal results.

The human-trained switch recalibration had lower probability error on held-out human opponents in the earlier analysis. Here, the stochastic simulated V5 opponents switched 271 times in 4,356 occupied-slot choices (6.22%). Frozen switch probability averaged 6.31%, against 9.43% after human calibration. The public model increased Brier loss from 0.0360 to 0.0506 and negative log likelihood from 0.1237 to 0.1815. The root-mean differences were +0.0138 (0.0070 to 0.0206) and +0.0548 (0.0368 to 0.0729), respectively. This is calibration transfer across different opponent populations. The human coverage and probability evidence remains relevant to real opponents, but improving calibration for one population does not establish better decisions in another.

### Candidate quality and search ranking

| Incumbent matrix scoring rule | Agreement with resolved pairwise terminal preferences | Highest-scoring row vs raw |
|---|---:|---:|
| Expected opponent-prior payoff | 677/1,109 (61.0%) | +3.34 points [0.45, 6.23] |
| Worst joint-reply payoff | 678/1,109 (61.1%) | +1.91 points [−0.97, 4.79] |
| Equilibrium-mixture payoff | 693/1,109 (62.5%) | +2.78 points [0.11, 5.44] |

The 12 terminal outcomes per candidate leave considerable uncertainty, especially when choices end in the same result. Direction agreement counts only empirically and numerically distinguishable preferences. The actual regularized solver distribution would gain an estimated 2.74 points over the raw choice in this sample (approximate 95% interval +0.003 to +5.48), on the borderline of the exploratory uncertainty estimate. Its chosen-policy improvement remains uncertain. The cross-fit terminal-informed selector gained 6.73 points (3.88 to 9.57) using the same candidate set. Therefore the existing candidates include useful alternative decisions, and the frozen search evaluation selects them inconsistently. The ranking-rule alternatives are exploratory and require independent confirmation before changing how the search scores actions.

Retain the original search for now. The human-tuned forecast and diversity interventions did not produce a confirmed midgame gain, and the prior-reweighting control has only a small effect. The candidate-headroom diagnostic supports investigating stronger public-information scoring and the expected-versus-worst-response trade-off. A more reliable teacher could justify another distillation trial, contingent on independent public-information outcome evaluation. The earlier student pilot and these small, uncertain isolated gains do not support a larger teacher-training campaign yet.

The full report and machine-readable confidence estimates are in `report.md` and `summary.json` within the run folder. `prior_choices.json` and `prior_summary.json` document the separate predeclared scoring control. These offline outcomes do not establish what would occur against human opponents or the full live-search budget.

## Is the error all in the opponent prediction?

A post-hoc check splits the 12 independent terminal draws into two halves. Of 2,549 candidate pairs, only 652 produced a non-tied preference in both halves. Of those, 511 (78.4%) agreed across halves. On that more consistent subset, the incumbent equilibrium score picked the observed direction for 336/511 (65.8%). Sampling noise accounts for some uncertainty but many repeatable preferences still differ from the matrix ranking.

To isolate one source of uncertainty, I also gave an offline selector the actual simulated opponent reply for that turn, including move targets. It could only use existing matrix columns, preserving relative weights among matching worlds. For unrepresented replies it kept the highest equilibrium-score choice. Of 2,304 draws, 1,982 had a matching identity pair and 1,966 also matched the exact order. Knowing that reply changed 671 choices and raised mean terminal score by 1.78 percentage points (approximate 95% interval −0.17 to +3.72) against taking the highest equilibrium-score row. This comparison uses unavailable future information. It cannot isolate hidden-team errors from leaf evaluation, continuation assumptions or the penalty for low-prior actions. It gives no clear evidence that predicting this turn's reply alone fixes the ranking.

Reproduce using `.venv/bin/python -m offline.v5_midgame_attribution`. See runs/v5_midgame/full/attribution.json.
