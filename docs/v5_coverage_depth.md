# Depth-only search audit on saved rated games

Depth-only search won 38 of its 90 games, compared with 50 for original search. The analysis of its actual decisions finds **an opponent-response coverage weakness, but does not establish that deeper forecasts are worse on average**. When the extra turn changes our choice, the model's searched replies cover less of the actual opponent behavior recorded in the games. Some individual changed moves look substantially worse against an observed reply the search underweighted or omitted. The independent continuation forecasts remain uncertain overall.

## Scope

Use the 90 saved depth-arm games from the 270-game original/width/depth trial, with the original six-layer V5 C policy, eight candidates per side, 10 public information worlds, four random futures and the original 1% own-action probability filter. All 821 non-preview decision traces have recorded search seeds and the random-generator state immediately before selecting the search action. No new games were played.

The saved trace records the shallow strategy and the final depth strategy. Re-select both using the same captured random-generator state. This allows a direct comparison of what the player would have chosen if it had retained the shallow strategy at that exact observed position. It does not reconstruct the rest of the game after a changed choice.

## How often depth changed the action

| Public battle phase | Decisions | Depth evaluated | Same-draw changed |
|---|---:|---:|---:|
| Initial turn | 90 | 90 | 17 (18.9%) |
| Turns 2–5 | 347 | 347 | 51 (14.7%) |
| Turn 6 onward | 234 | 234 | 23 (9.8%) |
| Forced switches | 150 | 0 | 0 |
| **Total** | **821** | **671** | **91 (13.6% of evaluated)** |

All 671 original recorded selections reproduce with the saved random draws. The 91 changes occurred in 59 games. Of those 91, 49 occurred in wins and 42 in losses. Comparing a game's outcome according to its number of changed actions would be misleading because earlier actions, battle difficulty and game length determine which decisions are reached.

The prior fixed-position offline comparison tested simultaneous move choices on turns 2–5 only, with the source trajectory and later continuation policy frozen. In these live depth games, 347/671 (51.7%) evaluated decisions and 51/91 (56.0%) changes occur in that phase. Forty changes were outside the earlier test's phase, including 17 opening choices. Unlike the earlier combined width/depth treatment, depth-only search was skipped at all 150 forced-switch requests in this campaign.

## Actual reply coverage

We reconstructed all 671 ordinary move decisions using each saved public protocol prefix, stopping before the action. All reconstructed state, legal-action and public-belief fingerprints matched their recorded evidence. The same model and original root candidate-selection code generated opponent reply columns in each possible hidden-information world. In the coverage scan the simulator is stopped at the first branch batch, after candidates have been selected. On the 36 complete same-seed changed-decision replays described below, the fast candidate scan and full matrix solver gave identical observed-reply coverage.

Only after reconstructing candidates do we join observed opponent move and voluntary switch identities from the public replay. Moves include the Mega flag, but the label does not identify a hidden submitted target when the replay is ambiguous. The measures below therefore describe coverage of observed action components, with exact joint plan coverage potentially lower. Unknown components (for example moves that never execute) are masked.

| Observed opponent label | Depth changes, covered in any world | Depth unchanged, covered in any world |
|---|---:|---:|
| Joint plan, both components known | 52/70 (74.3%) | 353/436 (81.0%) |
| Move component | 127/137 (92.7%) | 792/846 (93.6%) |
| Voluntary switch component | 9/15 (60.0%) | 54/68 (79.4%) |

For joint known plans on changed positions, 67/70 were legal in at least one sampled world and 52 were selected. Fifteen were legal somewhere but omitted from all the selected columns, and three were absent from the sampled legal worlds. On unchanged positions the counts were 409/436 legal, 353 selected, 56 legal but omitted and 27 absent from sampled worlds.

An important additional measure is the total probability weight of sampled worlds in which a compatible observed reply was actually considered. For changed decisions, average weight is 53.2%, versus 66.2% for unchanged decisions. Resampling entire battles together 20,000 times gives a difference of −13.0 percentage points with an approximate 95% interval of [−22.7,−3.2]. Binary any-world coverage differs by −6.7 points [−16.7,+3.1]. The world-weight difference is visible across all three phases.

| Phase | Changed joint reply coverage, world weight | Unchanged |
|---|---:|---:|
| Turn 1 | 34.1% | 42.1% |
| Turns 2–5 | 54.0% | 64.7% |
| Turn 6 onward | 60.1% | 75.7% |

Wider root reply coverage would address the legal-but-omitted portion of this gap. It cannot make a reply available when the sampled hidden information excludes that reply. It is also possible that more tactically complex or uncertain positions both trigger more depth-driven changes and lead to poorer reply coverage. This analysis has not randomized reply coverage, so it cannot establish how much of the rated deficit it causes.

## Rebuilding the estimates for changed actions

Choose a fixed phase-balanced sample using seed 81262026, with 12 changed and 12 unchanged ordinary decisions each from turn one, turns 2–5, and turn 6 onward. The full search is rerun on the 36 changed decisions using the recorded public prefix, original search seed and selection RNG state. All 36 reproduce the exact shallow and depth action lists and both selected wires on the CPU, despite the original live evaluation using MPS. All 72 selected positions reconstruct their public beliefs.

In each reconstructed changed-position matrix, compare the live shallow and depth actions under the same opponent distribution: half the shallow opponent equilibrium strategy and half the shallow prior. Compare across the identical sampled worlds and columns, retaining the original regularized cell payoffs. Convert the signed value difference from [−1,+1] to win-probability-point units by dividing by two. This is a model valuation forecast, not a new independent win rate.

| Forecast comparing selected depth action with selected shallow action | 36 paired positions | Approximate 95% interval, grouped by battle |
|---|---:|---:|
| Original two-turn payoff | −0.51 pts | [−0.94,−0.17] |
| Blended two-/three-turn payoff | +2.68 pts | [+1.23,+4.17] |

The original matrix favored the shallow action in 25/36 positions; the blended matrix favored the depth action in 29/36. This is expected given selection by each solver. It confirms the deeper estimate changes ranking in practice, but does not show whether that change is accurate.

## Independent forecasts conditional on the opponent's observed reply

In 25 of the 36 changed positions we can label both opponent action components and reconstruct at least one compatible legal opponent plan. For each compatible sampled world and each possible target assignment, run both recorded competing move choices against the same opponent plan and four fresh random seeds. Repeat at two and three turns with the frozen V5 continuation policy and evaluate using the unregularized network value. No future opponent set information is supplied to the initial search. The executed reply labels are used only now, for retrospective comparison.

The opponent action types can be known while exact targets are ambiguous. To reflect uncertainty, calculate each world's minimum and maximum paired difference across compatible assignments, alongside the equal-assignment average. Average these with the weights of compatible worlds. These averages condition on both actions being legal in reconstructed worlds. They do not assert equal target likelihood in the actual game.

| Forecast of changing from shallow to depth | Paired positions / battles | Average over compatible target assignments | Approximate 95% battle-cluster interval |
|---|---:|---:|---:|
| Two turns, fresh seeds | 25 / 20 | +3.13 pts | [−4.40,+9.88] |
| Three turns, fresh seeds | 25 / 20 | +7.52 pts | [−1.51,+14.54] |

The range between the minimum- and maximum-assignment average is −4.80 to +10.77 points at two turns and −3.36 to +17.22 at three turns. Nine of the 25 positions have at least one compatible world in which the observed joint reply was omitted. These independently seeded estimates do not verify an average harmful effect of depth against actual opponent action identities. They still rely on the same model to choose subsequent actions and estimate position value, so they cannot validate the three-turn value forecast against actual human future behavior.

### Individual examples of response sensitivity

- In game 2732015759, turn 4, Heatran and Rillaboom face Regice and Basculegion. The shallow plan chooses Protect plus Grassy Glide; the depth plan chooses Flash Cannon plus Grassy Glide. The opponent executed Blizzard and Aqua Jet. That joint move identity was legal in all ten sampled worlds but in none of the searched columns. In the internal blended matrix the depth action was about 7.6 points better under the shallow opponent distribution. Against the compatible observed reply, the independently seeded three-turn forecast was 20.6 points worse, and the compatible target-variant range was entirely negative (−35.3 to −11.1 points). The game was lost.
- In game 2732062202, turn 9, Rillaboom and Primarina face Registeel and Basculegion. The depth choice changed Grassy Glide targeting Basculegion into High Horsepower targeting Registeel, leaving the other Pokémon's attack unchanged. The opponent executed Protect and Last Respects. Their joint plan was compatible with 97.0% of the sampled-world weight, but its selected-column coverage was only 58.2%. The internal blended matrix preferred the depth choice by 14.5 points. The three-turn forecast against the compatible observed reply favored shallow by 59.1 points, with a negative range of −88.5 to −27.9. This game was also lost.

These examples demonstrate a mechanism for some forecast errors. Observed replies may be uncommon under the model, excluded from the comparison matrix or inconsistently represented across sampled possible worlds. They are retrospective examples, selected because the paired forecasts had large negative differences. They do not establish that simply increasing search depth or coverage would change those games' outcomes. Changing our real choice can also change the opponent's realized action or future behavior.

## Next diagnostic

The current evidence supports a root reply-coverage experiment using the original checkpoint and paired shallow/depth choices. Measure whether broader and diverse opponent columns recover actual public reply identities and improve independent forecast outcomes on fresh positions, including turn one, midgame and late game. Preserve the same own-action candidates and public information boundary, and report actual reply coverage and full-game scores separately. The existing depth-only arm's rated result does not support promotion by itself.

## Reproduction

Use the repository virtual environment. All results and intermediate evidence remain in `runs/v5_coverage_depth/`.

1. `.venv/bin/python -m offline.v5_coverage_depth` verifies the exact same-draw census.
2. `.venv/bin/python -m offline.v5_coverage_depth_replay --shard 0` and the same command for shard 1 reconstruct the phase-balanced sample.
3. Repeat both shard commands with `--coverage-only` to reconstruct candidate reply coverage for all 671 normal decisions.
4. `.venv/bin/python -m offline.v5_coverage_depth_report` verifies the completed sample and produces the paired estimates, complete coverage and uncertainty summary.
