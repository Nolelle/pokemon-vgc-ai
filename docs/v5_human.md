# Learning joint opponent replies from public ladder battles

The frozen V5 policy gives far too much probability to its favorite joint opponent reply. Calibrating those probabilities from held-out public ladder decisions sharply reduces prediction error, and a model using generic move properties and public battle context improves further over simple probability flattening. Better probabilities have not yet demonstrated better playing strength. Candidate selection by diversity alone has at least as much joint-action coverage as the learned re-ranking in this sample.

## Data and separation

Use the saved V5 search arm of the December ladder sessions. Its reconstruction captured the original search's fetched candidate pairs for 795 regular turn decisions, from the verified public message prefixes of 100 rated games. Each root has up to ten public hypothetical worlds and up to 24 fetched legal joint orders in each world. The original capture also includes its actual selected eight columns, captured pair probabilities, labels joined from subsequent replay execution and whether the reconstructed public belief matched. We join the original public switch forecast's 17 features by battle tag, turn and slot. The fitted switch model's past predictions and the game result never enter features. Generic move properties come from `data/champions/moves.json`.

Replay names cannot establish whether a player is human. Eight normalized account names contain `bot` (including names such as `OneWrongMove_bot` and `rnady-bot`). Excluding those gives the primary non-bot-labelled opponent sample. The all-account sensitivity retains them. Unknown automation and aliases remain possible. These are genuine rated ladder actions, with an imperfect human proxy.

| Sample | Games | Opponents | At least one labelled slot | Both labelled slots |
|---|---:|---:|---:|---:|
| Non-bot-labelled | 72 | 43 | 582 | 444 |
| All accounts | 100 | 51 | 783 | 601 |

All roots and games from one normalized opponent username stay in the same fold. Five folds use a fixed hash order independent of outcomes. Every tested prediction uses parameters fitted on the other four folds. Roots with neither slot observable are omitted. Move labels match identity and Mega flag; switch labels match base species. An empty slot pass is an observed label. Unknown slots are marginalized over; submitted targets, undisclosed or prevented moves and unobserved opponent sets remain unavailable. This study predicts compatible observed executions.

## Model

1. Start with the original frozen joint-action probabilities for the fetched legal set of each public world. An observed action identity may match more than one target order. The prediction sums those probabilities, then combines the probabilities of compatible actions across worlds using their original world weights.
2. Fit a one-coefficient temperature model, where multiplying log probabilities by a learned number flattens or concentrates the distribution. The reference coefficient is one.
3. Fit a 24-feature joint conditional probability model. It includes the log pair probability, the sum of slot identity marginal log probabilities, the number of target variants, counts of switch, Mega, status, physical, spread and self-target actions, base power, priority, accuracy, condition-setting properties and interactions with the public HP, partner HP, switch head, incoming type pressure, bench and turn features. Joint terms distinguish two switches, two status moves and two damage moves. No opponent, species or move identity is a predictive parameter. Move IDs only retrieve generic game mechanics and establish label matching.
4. Each model minimizes the negative logarithm of the observed compatible action probability, with a fixed ridge penalty of 0.003 on deviations from the reference policy weights. In training, roots where the action has no compatible fetched candidate in any world cannot identify ranking parameters and are excluded. Their zero probability remains in reported all-root losses, floored at 10⁻¹². The final full models are frozen using the entire population after opponent-disjoint validation.

The primary model learns a log-prior coefficient of 0.112 (the temperature-only result is 0.123). That is a substantial correction to the original confidence. It is not a statement that the policy's action rankings contain no signal. Model training and evaluation run on one CPU thread.

## Held-out probability quality

Negative log likelihood (NLL) and Brier loss measure probability errors. Lower values are better. Joint Brier uses the sum of squared probability errors over compatible joint identities, with a possible range of zero to two. Switch Brier covers observed occupied switch/move slots. Supported NLL excludes roots with no matching retrieved action, while overall NLL includes them at the common probability floor.

| Non-bot-labelled method | NLL, all roots | NLL, supported roots | Joint Brier | Switch Brier |
|---|---:|---:|---:|---:|
| Original | 7.013 | 4.861 | 1.166 | 0.114 |
| Temperature alone | 4.748 | 2.360 | 0.906 | 0.081 |
| Joint model | 4.661 | 2.264 | 0.887 | 0.066 |

There were 527/582 supported roots, including 397/444 full tuples. The joint model reduces all-root NLL by 2.351 versus original (approximate 95% opponent-clustered interval −2.848 to −1.855), and by 0.087 versus simple temperature (−0.145 to −0.029). The joint Brier change relative to temperature alone is −0.019 (−0.039 to +0.002). The extra context features therefore establish a modest additional NLL improvement on the held-out sample.

On the original distribution, 148 of 444 full tuples had predicted top-identity confidence above 80%. Average confidence was 91.96%, but those predictions were right only 27.03% of the time. On the joint model, 200 predictions fell below 20% confidence, with 14.83% average confidence and 14.0% observed accuracy. Another 185 predictions fell in the 20–40% bin with 27.35% mean confidence and 28.65% accuracy. This substantially reduces the original confidence error. There is still unresolved support missing from all fetched worlds for 47 fully labelled roots.

In the all-account sensitivity, original/temperature/joint overall NLL was 7.047/4.956/4.890 and supported-only NLL was 4.704/2.375/2.302. The joint versus temperature NLL change was −0.066 (−0.114 to −0.018). Therefore, the additional improvement is visible with or without the account-name filter.

## Eight-column reply coverage

Only candidates available in the captured 24-pair fetch can be re-ranked. Keep the original per-world column count. The diversity selector is the previously tested strategy that keeps the top two by probability and then chooses candidates to cover new slot/action identities. Complete joint coverage requires a compatible two-slot action in the same column and world.

| Selector | Non-bot-labelled full tuples | All-account full tuples |
|---|---:|---:|
| Original incumbent | 325/444 (73.20%) | 435/601 (72.38%) |
| Raw prior top eight | 322/444 (72.52%) | 430/601 (71.55%) |
| Raw prior + diversity | 350/444 (78.83%) | 467/601 (77.70%) |
| Temperature top eight | 322/444 (72.52%) | 430/601 (71.55%) |
| Joint model top eight | 338/444 (76.13%) | 439/601 (73.04%) |
| Joint model + diversity | 348/444 (78.38%) | 453/601 (75.37%) |

In the non-bot-labelled sample, learned top eight improves upon original incumbent coverage by 2.93 percentage points (−0.97 to +6.83). The learned model combined with diversity changes coverage versus raw diversity by −0.45 points (−3.20 to +2.29). The non-bot-labelled switch identity coverage is 56/76 for original, 67/76 for raw diversity and 68/76 for joint diversity. The joint model also improves the mean weight of public worlds covering the complete tuple under simple top-eight selection by 5.63 points versus raw top eight (2.12 to 9.13), but this improvement does not persist with all accounts (0.44 points, −3.23 to +4.12).

These results justify a probability calibration control in search while providing no confirmed coverage benefit from replacing existing diversity rules with the trained ranking.

## Reproduce

- `.venv/bin/python -m offline.v5_human` writes the non-bot-labelled fold results, predictions and final coefficient vectors to `runs/v5_human/`.
- `.venv/bin/python -m offline.v5_human --all-accounts` repeats the opponent-disjoint study including the bot-named accounts.
- `.venv/bin/python -m offline.v5_human_report` records paired intervals directly from held-out predictions in `paired_comparisons.json`.
- `offline.v5_human.adjusted_prior(world, slot_features, coefficients)` is the offline public-search adapter. It scores the actual 24 fetched pairs, then restricts their new normalized distribution to the existing matrix columns. It preserves the original priors when any selected column lacks fetched support. The inputs are the same public world signatures, policy probabilities and slot feature vectors used in the training study. `probabilities(signature_features(...), coefficients)` also exposes full-fetch probabilities if a future search uses them to generate columns.
- `.venv/bin/python -m offline.v5_human_matrix` applies the frozen non-bot-labelled coefficients to four already collected scoring panels. The unchanged incumbent solution is independently reconstructed before trying both updated prior methods. The decision artifacts are produced from the roots before reading terminal results. The intervention keeps the originally simulated payoff matrices and candidate columns.

No live bot or existing source files were changed.

## Fixed-column public search test

Apply the frozen non-bot-labelled temperature and joint models to the four previous V5 scoring panels. Those are 768 positions generated against 48 simulated opposing rosters, with 12 paired terminal continuations per candidate and 48,660 distinct continuation branches. The labels used to train the calibrated priors came entirely from the separate public ladder sample. Both methods only reweight the fixed incumbent matrix columns. The original solver settings, worst-case mixture, simulations, own candidate set and random choice seed are identical. The incumbent's probability vector, scalar value and chosen action were recovered exactly on all 768 roots before the alternative priors were solved.

| Method | Win points | Decisions changed | Change versus incumbent, percentage points |
|---|---:|---:|---:|
| Original incumbent | 74.60% | 0 | Reference |
| Learned temperature | 73.65% | 92 | −0.94 [−1.70, −0.19] |
| Learned joint | 73.80% | 93 | −0.80 [−1.52, −0.09] |

Intervals are approximate 95% paired intervals grouped by opposing roster across all four panels. The learned joint changes by panel were −0.52, −1.13, −0.95 and −0.61 percentage points. No panel gained from the new priors. The temperature control also lost in all four panels.

Keep the incumbent search prior. The probability calibration learned from rated ladder executions transfers poorly to these continuations against the simulator's fixed model-generated opponent policy. It is evidence against applying this adjustment directly for the existing simulator benchmark. The opponents and continuation settings are different from the human-proxy sample, so this test cannot establish the playing-strength effect against human players. The prior-only intervention also does not simulate newly re-ranked candidate columns. Results and all frozen choices are in `runs/v5_human/matrix_summary.json` and `matrix_choices_*.json`.

Validation completed successfully, including 11 focused existing and new tests for the public feature, label, coverage and reweighting boundaries, Ruff and Git diff checks.
