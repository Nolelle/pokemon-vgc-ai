# Rated-preview offline test of wider opponent search

The existing 48-roster expanded development pool had almost no exact six-species overlap with the 470 recent rated ladder games. The direct public ladder comparisons also established that V5's eight-column opponent search misses many actual replies, especially on turn one. This experiment tests whether considering more opponent replies improves complete games against a roster distribution closer to those rated games and several opposing policy styles.

## Reconstructed roster pool

Read the complete opponent previews in the 200 games in `runs/ladder-v5-search-ab` and the 270 games in `runs/ladder-v5-ablation`. There were 132 distinct base-species rosters and 133 distinct rosters retaining battle-relevant formes. Preserve all 133 exact public previews and their empirical game counts, including repetitions. The three most frequent rosters account for 131 of the 470 games, so an equally weighted draw from unique rosters would substantially change the observed distribution.

Reconstruct playable sets by preferring available matching six-species teams. Sources are the local public open-team-sheet replay corpus, earlier validated open-sheet pools, and the frozen V5 training team library (which includes synthetic teams). Open-sheet Stat Points are inferred using the existing usage spread estimates. When a complete matching roster is unavailable, rank individual complete sets using overlapping source-team species and publicly executed move and revealed-item evidence from the corresponding 470-game roster. Assemble a six-member team with distinct held items. For species or items lacking adequate complete sets, complete the public set priors with observed compatible moves, legal abilities, learnsets and inferred Stat Points from the exported Champions data. Validate the emitted team with both the pinned Showdown format validator and pikapro.

| Measure | Result |
|---|---:|
| Rated games represented | 470/470 |
| Exact public forme rosters represented | 133/133 |
| Base-species rosters represented | 132 |
| Matching complete source rosters | 44, representing 263 rated games |
| Recombined rosters | 89, representing 207 rated games |
| Selected individual sets completed from public priors | 25 of 798 |
| Distinct observed per-game move identities represented in sets | 3,269/3,307 (98.85%) |
| Roster-level training overlaps | 26 forme rosters, representing 164 rated games |
| Exact training packed teams | 11 |

The output retains source lineage and frequency, rather than treating reconstructed sets as ground truth. The matching-source label in the manifest describes the six-forme match to an available team. It cannot establish the hidden sets of the actual rated opponent. Observed moves and items provide retrospective construction evidence and may include changed items or other publicly ambiguous events. Team previews reveal neither the opponent's submitted team order nor all sets. Repeated observations of one roster can also represent different players and set variants. The construction currently chooses one representative reconstructed team per forme-specific roster. Training-overlap rosters are retained to preserve the empirical distribution and analysed separately. The final reserved evaluation pool was not used as a set source.

## Paired complete games

Draw 96 pairs proportionate to the observed 470-game frequencies using a systematic draw whose allocation differs from the exact quota by less than one pair per roster. The frozen seed `19261220` selects 59 distinct opponent rosters. The panel has 62 training-disjoint pairs and 34 training-overlap pairs. There are 48 pairs in each simulator seat. The team is the fixed ladder team, with the same frozen V5 C six-layer, 1.5-million-game checkpoint in both evaluated arms.

Each pair runs two complete games, always keeping the ladder team and reconstructed opponent in the same seats, with identical simulator seed, deterministic no-search V5 preview and request-indexed per-seat random seeds. In one game the ladder team uses the original matrix search. In the other it uses the same search with up to 24 opponent candidate replies instead of eight. The own-candidate limits, 1% own-prior cutoff, 10 public worlds, four future draws, 2,000 solver iterations and two-turn depth remain the same. Opponent diversity re-ranking and selective blend are disabled in both arms.

Assign one of three opposing policy styles to each pair, 32 pairs per style. Both arms within a pair face exactly the same style and checkpoint.

- Original matrix search using the eight-reply incumbent.
- Greedy V5 choosing its highest-probability legal joint action.
- Sampled V5 choosing from the full factored neural policy probabilities with the existing autoregressive slot and legal-mask decoder.

These policies create differing response distributions. They remain related to the V5 model and are imperfect substitutes for real opponents. Forced replacement choices use the same cheap legal policy for all methods. Game decisions access only their personal `PublicGame` view, own exact team and real public history. The complete reconstructed opponent team is private to that opponent. The evaluated search rebuilds hypothetical opponents from public observations and the existing prior. After both sides have selected their choices, the audit compares the actual submitted reply identity with the candidate replies in every estimated world. Move identity and Mega flag are matched without target, consistent with the earlier rated replay coverage audit.

Apply the production deadline guard with a separate conservative simulated timer per seat, as in the existing full-game harness. All measured search deadlines, raw fallbacks, effective opponent widths, candidate reply coverage, latency and minimum remaining bank are recorded. The local timer excludes opposing computation, simulator advancement and post-timeout cleanup, and does not simulate live server timeout expiry. Actual runtime guard enforcement accounts for CPU contention between the two workers.

The primary effect estimate is the change in the ladder team's win-point score from original to wider across matched pairs, including draws as half a point. Approximate 95% intervals group repeated base-species rosters. Also report the training-disjoint and training-overlap subsets and each opponent style. A positive interval excluding zero would support further offline replication. Ratings still require prospective public evaluation.

## Reproduction and independent checks

Build and verify the pool against the recorded previews and both engine validators.

```sh
.venv/bin/python -m offline.v5_coverage_pool
.venv/bin/python -m offline.v5_coverage_pool --verify
```

Launch two processes, one per shard, using the same frozen output directory. Each completed matched pair is written atomically. Repeating the command resumes the same planned schedule.

```sh
.venv/bin/python -m offline.v5_coverage_pool_games --out runs/v5_coverage_pool/width24 --pairs 96 --seed 19261220 --width 24 --shard 0
.venv/bin/python -m offline.v5_coverage_pool_games --out runs/v5_coverage_pool/width24 --pairs 96 --seed 19261220 --width 24 --shard 1
```

Verify each game through independent replay of the submitted choices. Check actual own-seat observation, public history and legal action hashes, treatment assignment, seeds, timer arithmetic, selected search mixture and legal mapping, reproducible greedy and sampled replies, coverage labels, terminal public logs and outcomes. Save the aggregate only after all successful pairs are verified.

```sh
.venv/bin/python -m offline.v5_coverage_pool_games --out runs/v5_coverage_pool/width24 --pairs 96 --seed 19261220 --width 24 --verify
```

The focused tests in `tests/test_v5_coverage_pool.py` check weighted frequency allocation, style and seat balance, public move identity extraction, and complete two-arm games against each opponent style with corruption rejection on independent replay.

## Verified result

Both workers completed all 192 games, and independent playback verified every pair. The original search earned 73 wins in 96 games. The wider search earned 66 wins, changing the win/loss outcome in 17 pairs (12 worse, five better). The approximate intervals below are in percentage points and group repeated base-species rosters within the applicable sample.

| Opponents | Pairs | Original | Wider 24 | Change [95% interval] |
|---|---:|---:|---:|---:|
| All | 96 | 76.04% | 68.75% | −7.29 [−16.64, +2.06] |
| Training-disjoint rosters | 62 | 75.81% | 72.58% | −3.23 [−14.26, +7.81] |
| Training-overlap rosters | 34 | 76.47% | 61.76% | −14.71 [−28.82, −0.59] |
| Original-search opponent | 32 | 68.75% | 46.88% | −21.88 [−41.79, −1.96] |
| Greedy V5 opponent | 32 | 84.38% | 81.25% | −3.13 [−13.70, +7.45] |
| Sampled V5 opponent | 32 | 75.00% | 78.13% | +3.13 [−10.82, +17.07] |

The overall interval includes zero, and this wider variant failed the prespecified improvement condition. The subgroup estimates are descriptive and have no multiple-comparison adjustment.

| Measured decision cost | Original | Wider 24 |
|---|---:|---:|
| Search requests | 645 | 658 |
| Deadline fallbacks | 0 | 48 (7.29%) |
| Median time | 2.12 s | 5.79 s |
| 95th percentile | 3.96 s | 10.61 s |
| Minimum estimated remaining bank | 330 s | 270 s |

All 610 wider searches that completed returned an effective opponent limit of 24. Two reported other budget trimming. The deadlines cost the wider variant 48 raw-policy fallback decisions while the original completed every search. These numbers include concurrent CPU inference and the conservative simulated clock; the decision cost on the live MPS (Apple Metal Performance Shaders) backend may differ.

On the 610 completed wider searches, compare both candidate sets within exactly the same simulated public position and sampled worlds. The eight-column original reply set covered 559 submitted opposing joint action identities (91.64%), whereas the expanded set covered 567 (92.95%). The gain was 1.31 percentage points. At turn one, wider coverage was 89/92 (96.74%), versus 85/92 (92.39%) for the same-world original columns. The original arm's own across-game baseline coverage was 597/645 (92.56%), with 89/96 (92.71%) on turn one.

The retrospective roster reconstruction and three opponent styles still produced a much higher joint reply coverage than the roughly 75% overall and 56–58% opening values in the rated replay studies. The wider recipe therefore failed to replicate the rated reply distribution or demonstrate better gameplay under the measured guard. Keep the original opponent-column width in this configuration. The missing rated replies remain an independent prediction and evaluation question. Full per-pair records and verified aggregates are in `runs/v5_coverage_pool/width24/summary.json` and adjacent `pair-*.json` files. No public ladder games or model training were performed.

## Supplemental eight-column diversity comparison

The reply-ranking audit found that choosing diverse identities within eight columns covered more actual rated replies without increasing the matrix width. Test this independently using the identical 96-pair rebuilt-roster schedule, seed, team seats, previews, opponent styles, checkpoint, search settings and clock policy. Repeat the incumbent games under the same CPU conditions rather than borrowing their scores from the earlier width24 trial.

The challenger sets `opponent_actions=8` and `opponent_diversity=True` on the evaluated ladder team only. Both arms retain the original own-action cutoff, 10 worlds, four future draws and two-turn search. The opposing search policy continues using standard eight columns. Reuse the complete-game harness and independent replay checks. Verify the requested width and diverse-ranking flag for every completed search. Record added and lost reply coverage on the same public worlds, split by opening turn and later turns, as well as actual win-point changes and timing.

Run both shards, then independently verify every completed pair.

```sh
.venv/bin/python -m offline.v5_coverage_diverse --shard 0
.venv/bin/python -m offline.v5_coverage_diverse --shard 1
.venv/bin/python -m offline.v5_coverage_diverse --verify
```

Outputs reside under `runs/v5_coverage_pool/diverse8`. The plan must exactly match the reference width24 plan's pool, schedule and frozen source hashes (apart from the declared challenger treatment and newly introduced runner).

### Verified diverse-eight result

All 192 supplemental games independently replayed successfully. The repeated original search produced exactly the same 73 wins out of 96 games as the width24 panel. Diverse ranking won 67 of 96, improving four paired outcomes, worsening ten and leaving 82 unchanged.

| Opponents | Pairs | Original | Diverse 8 | Change [95% interval] |
|---|---:|---:|---:|---:|
| All | 96 | 76.04% | 69.79% | −6.25 [−13.86, +1.36] |
| Training-disjoint rosters | 62 | 75.81% | 69.35% | −6.45 [−17.64, +4.74] |
| Training-overlap rosters | 34 | 76.47% | 70.59% | −5.88 [−12.83, +1.07] |
| Original-search opponent | 32 | 68.75% | 43.75% | −25.00 [−39.49, −10.51] |
| Greedy V5 opponent | 32 | 84.38% | 84.38% | 0.00 [−8.84, +8.84] |
| Sampled V5 opponent | 32 | 75.00% | 81.25% | +6.25 [−2.46, +14.96] |

Both methods completed every requested search (645 and 658 respectively), with zero fallbacks or budget trims and an eight-column effective limit throughout. The median decision time was 2.16 seconds for original and 2.14 seconds for diverse. The 95th percentiles were 4.04 and 3.99 seconds. Both retained at least 330 seconds in the estimated bank. Thus the adverse aggregate outcome estimate was observed without the wider matrix's deadline cost.

On diverse-eight's 658 searched positions, the standard eight columns covered 606 actual submitted joint reply identities (92.10%). Diverse ranking covered 610 (92.71%), gaining eight identities while losing four. Turn-one coverage was 89/96 to 92/96 (92.71% to 95.83%, four added and one lost). Later-turn coverage was 517/562 to 518/562 (91.99% to 92.17%, four added and three lost). The ranking audit uses the same hypothetical worlds and observed reply on both sides of each coverage comparison, so it isolates column selection from the subsequent divergence in the games.

Diverse-eight failed the primary win-point improvement condition. The result also shows that a small gain in actual reply coverage on this offline population does not guarantee an improvement in playing strength. Retain the incumbent configuration. The summary is `runs/v5_coverage_pool/diverse8/summary.json`. No rated games, checkpoint edits, or modifications to the frozen experiment harness were made.
