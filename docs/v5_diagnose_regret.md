# Does matrix search improve on the raw V5 C policy?

The latest 200 rated games provide **no convincing evidence that search overrides are harmful on average**. On 66 independently evaluated changed decisions, the raw network action scored 71.4% in paired terminal continuations, and the selected search action scored 73.6%. The estimated improvement of +2.18 percentage points has an approximate 95% interval of [−3.13,+6.71]. There are individual severe mistakes as well as substantial improvements. Expanding the opponent reply shortlist from eight to 24 did not establish an improved override effect.

## Census of legal mapped overrides

Use the 100 games per arm from `runs/ladder-v5-coverage`, which compared eight vs 24 opponent reply columns with the original checkpoint, same ladder team and eight own actions. The original eight-reply arm won 55 games, and the 24-reply arm won 47.

The public game protocol is replayed up to each decision, using the recorded own team and public prefix. At each request the raw V5 model selects its highest-probability legal joint action from its live ChannelSession observation and ContextOrder history. The output is mapped back to an enumerated legal Showdown order. We compare that actual mapped order with the action the ladder player sent. The raw top-one action is identical whether the model retrieves one or four ranked choices.

All 1,768 non-preview decisions across the 200 games reconstructed with identical state, legal-action and public-belief fingerprints. All raw choices mapped to legal requests, all recorded executed choices were present in those requests, and comparisons agreed exactly with the saved search-override flags and wire comparisons.

| Phase | Eight replies, mapped changes / decisions | 24 replies, mapped changes / decisions |
|---|---:|---:|
| Turns 1–2 | 95/200 (47.5%) | 96/200 (48.0%) |
| Turns 3–5 | 121/287 (42.2%) | 140/286 (49.0%) |
| Turn 6 onward | 103/249 (41.4%) | 73/210 (34.8%) |
| Forced switch requests | 19/166 (11.4%) | 18/170 (10.6%) |
| **All non-preview decisions** | **338/902 (37.5%)** | **327/866 (37.8%)** |

Wider reply search thus did not materially change the overall frequency of overrides in this campaign. It overrode more often on turns 3–5 and less often late. These are descriptive frequencies along different actual game trajectories.

The ordinary override decisions with both opponent action components conservatively observed are 228 for eight replies and 224 for 24 replies. The forced-switch requests are counted above, but excluded from this paired simultaneous-reply experiment.

## Paired independent terminal experiment

Select a fixed random sample with seed 49260206. For each arm and each phase (turns 1–2, 3–5, and 6 onward), draw 12 mapped-override positions having both opponent action components observed, at most one position per battle. This produces 72 different battles. The phase-balanced design avoids allowing one phase to dominate the experiment. Six positions have no compatible opponent reply in any of ten sampled public-information worlds and are excluded without replacement. In every excluded position, both own mapped actions were available, but none of the ten possible worlds supported the observed opposing move identities. The final sample contains 66 positions, 33 per arm.

At each position:

1. Rebuild the same public-prefix battle and V5 history. Independently construct ten opponent hypotheses using the existing fog-safe mirror.
2. In every hypothesis map both the recorded search action and the original network action to legal simulator choices. Then use the observed public opponent move identities, Mega flags and voluntary switch destinations to identify compatible legal opponent joint plans.
3. Draw 16 fresh independent world/reply/engine-seed combinations, weighting compatible worlds by the original hypothesis weights and choosing uniformly among any compatible target assignments. For each draw, fork the same world twice. One branch executes the raw action and the other the chosen search action, against the exact same opposing reply and engine seed.
4. Continue both branches with the frozen V5 model selecting stochastic actions from each seat's current fog-safe observation and simulated event history. Match random action draws by seat and decision index. Continue until a winner or draw is reached, with no search and no value-network scoring.

Every root fork is checked against its initial state's observations and available request types. All initial and later submitted actions must be legal. All 2,112 branches reach a terminal result. Future opponent actions are not read into the original choice or initial world construction. The actual first opponent move identity is used only to define the retrospective counterfactual.

The experiment evaluates a single changed move followed by neural play and a fixed hypothesized opponent reply. It is not a simulation of what the same human would necessarily have submitted if we had made a different choice. When targeting is ambiguous, all compatible target assignments are considered eligible, and the weighting assumes equal probability across them. Sampled sets with no compatible observed reply have no directly observed target-conditioned comparison. The mean compatible world mass was 91.6% for eight and 80.9% for 24. These limitations matter for interpreting the estimates.

## Terminal results

| Opponent reply width | Sample positions / fresh paired draws | Raw action | Search action | Search minus raw | Approximate 95% interval |
|---|---:|---:|---:|---:|---:|
| 8 | 33 / 528 | 77.65% | 80.11% | +2.46 pts | [−9.01,+10.35] |
| 24 | 33 / 528 | 65.15% | 67.05% | +1.89 pts | [−3.82,+7.33] |
| Both | 66 / 1,056 | 71.40% | 73.58% | +2.18 pts | [−3.13,+6.71] |

Intervals come from 20,000 draws resampling all sampled positions from each opponent account together (22 distinct accounts combined). This accounts for repeated opponents and avoids treating all terminal branches as independent observed positions. The raw model's much higher absolute score on the eight-reply sample indicates the two arms reached different positions. Only the within-position paired improvement measures the effect of the selected action under this continuation.

Reweighting each arm's phase-specific paired gain according to the full count of observable ordinary overrides gives +2.67 points for eight replies (interval [−9.00,+10.84]) and +0.66 for 24 replies ([−6.63,+5.72]). These population weights are descriptive for the observable eligible subset. The six excluded positions could still differ systematically.

The eight-reply action helped at 19 of 33 positions, harmed at six and tied at eight. The 24-reply action helped at 12, harmed at 12 and tied at nine. Across 528 fresh paired draws apiece, the search action improved the terminal result in 70 versus 65 draws, worsened it in 57 versus 55 and tied in 401 versus 408. This paired evidence does not support replacing search with raw policy or asserting that the wider search reduces override regret.

### Exploratory phase breakdown

| Phase | 8 replies, sample / gain | 24 replies, sample / gain |
|---|---:|---:|
| Turns 1–2 | 10 / +1.25 pts | 11 / +5.68 pts |
| Turns 3–5 | 12 / +9.90 pts | 11 / −5.11 pts |
| Turn 6 onward | 11 / −4.55 pts | 11 / +5.11 pts |

Every phase-specific interval includes zero. The opposite signs in turns 3–5 and late are hypotheses, not confirmed phase-dependent search rules. The sample includes only overrides with both observed reply components; other requests and unchanged actions are outside this outcome comparison.

### Opponent coverage and individual errors

The saved search traces show that six of the 33 reconstructed eight-reply positions omitted the observed joint reply from every selected world. All 33 reconstructed 24-reply positions included a compatible observed identity in at least one selected world. The eight-reply omitted subset has only six positions and gained +3.13 points when comparing search to raw in the continuation. No reliable omission-specific regret difference can be inferred. Covering the root opponent reply also does not ensure accurate downstream ranking.

Examples selected after inspecting the paired outcomes show both directions:

- Eight replies, battle 2732118568, turn 2. Raw chose Heat Wave and Protect; search chose Protect and a switch to Rillaboom. Against the opponent's observed Zap Cannon and Dragon Energy, the raw action won 12 of 16 terminal continuations and the search action won two. The opponent identity was covered by searched columns. All sampled world weight supported a compatible reply.
- Eight replies, battle 2732132739, turn 6. Raw chose Heat Wave and Protect; search chose Heat Wave and Hyper Voice. Against Expanding Force and Helping Hand, the raw action won 12 of 16 and search won three. The observed opponent identity was covered. This suggests valuation or policy-continuation error can remain even when reply discovery succeeds.
- Eight replies, battle 2732097864, turn 4. Raw chose Protect and a switch to Rillaboom; search chose Earth Power and Mega Tailwind. Against observed Sludge Bomb and Hyper Voice, raw won six of 16 and search won 15.
- Twenty-four replies, battle 2732115632, turn 1. Raw chose a Heatran switch and Protect; search chose the same switch and Gunk Shot. Against Follow Me and Mega Hyper Voice, the raw action won five of 16 and search won 11.

These finite-rollout comparisons demonstrate that both beneficial and harmful overrides can occur after opponent candidates are discovered. They cannot assign a deterministic counterfactual outcome to the ladder game or isolate the cause of any one error between set sampling, rollout policy, depth, value estimate and equilibrium calculation.

## Decision

The eight-reply search remains the measured rated baseline. The wider arm improved observed reply coverage but did not establish better terminal override quality or rated wins. The current experiment weakens the hypothesis that search in general makes systematically worse decisions than the raw policy. It leaves open whether calibration and longer sampled continuations can improve ranking among actions that are already legal and searched. A fresh independent whole-game comparison would be required before promoting a modified ranking or gating strategy.

## Reproduction

The scripts use local saved evidence only. No new games were played, and simulator branches are offline hypotheses.

- `.venv/bin/python -m offline.v5_diagnose_regret --shard 0` and shard 1 reconstruct the full mapped-override census.
- `.venv/bin/python -m offline.v5_diagnose_regret_terminal --shard 0` and shard 1 run the fixed paired terminal sample, with the seed of each fork and continuation preserved.
- `.venv/bin/python -m offline.v5_diagnose_regret_report` verifies complete census and sample keys, legal terminal-score ranges, and produces coverage, phase and account-cluster summaries in `runs/v5_diagnose_regret/summary.json`.
