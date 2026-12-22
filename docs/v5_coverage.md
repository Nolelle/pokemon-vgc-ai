# Does covering more opponent actions win additional games?

## Decision and design

Keep the original six-layer V5 C weights, own eight-action limit and original prior cutoff, two-turn lookahead, ten hidden-team samples, four simulation draws, 2,000 solver iterations, policy team preview and ladder team. Vary only the enemy replies considered per sample. The control uses the existing eight-column search with its anti-crowding reserve. For the diversity test keep the two highest-ranked replies and prefer additional moves or switch destinations in either slot, breaking ties by model ranking. All selectors use the same first 24 fetched pairs and filter illegal orders.

The primary live outcome is win points per game (one for a win, half for a draw). The test compares 100 original games to 100 games with the highest-coverage shortlist that passes local timing and legality checks. Play 20 cycles with one five-game block per setting and randomized order, ten cycles each way, on the same account. The shared rating is descriptive. Estimate a 95% interval by resampling 20 cycles, then separately resample by opponent to check repeated matchups. Compare common opponent and roster groups weighted by the smaller group count. Keep the default unless a positive difference survives both interval checks. This sample can leave modest changes unresolved.

## Previous 470 rated games

The prefix replay reads only the information available at each request, validates state, legal choices and beliefs, and records the fetched replies before using public execution labels. A match requires the opponent move and Mega status or voluntary switch destination. Targets and prevented or ambiguous actions cannot reliably be inferred. Joint coverage requires both actions together in one candidate in at least one world, on turns with both labels. A candidate can be present in a low-weight world. Coverage alone does not say how much the search trusts it.

| Reply cap | Original ranking | Diverse ranking | Opening, original | Opening, diverse |
| --- | --- | --- | --- | --- |
| 8 | 75.37% | 79.84% | 56.68% | 69.31% |
| 12 | 80.49% | 84.24% | 62.82% | 72.20% |
| 16 | 84.92% | 86.32% | 68.95% | 73.29% |
| 24 | 90.11% | 90.11% | 78.70% | 78.70% |

At 24, reordering retains the entire fetched set. Use the original order for the live challenger to isolate width. The diversity rule at eight raised voluntary switch coverage from 77.4% to 90.1%, close to 91.2% at 24. There were 2,639 observable joint turns and 277 observable openings. The original selector reproduced both prior campaigns' selected lists and hit counts. These games were used for choosing the challenger, not as live confirmation.

## Reproduction

Use `.venv/bin/python -m offline.v5_coverage_prefixes INDEX` for 0 and 1, then `.venv/bin/python -m offline.v5_coverage_screen`. Inspect the schedule with `.venv/bin/python -m ladder.v5_coverage_blocks reply24 --dry-run`. Omitting the flag runs or resumes public play. Analyze saved games with `.venv/bin/python -m offline.v5_coverage_live`. The campaign stores the actual reply columns plus the original eight replies on exactly the same sampled worlds. Compare both lists with the later public execution for a paired measure of additional coverage. The hypothetical list cannot tell us which move the bot would otherwise have chosen or whether that would have won. Only the randomized game comparison addresses the win question.

## Fresh Showdown results

**Keep the original eight.** The wider search covered more observed replies but did not win more games. All 200 games had a rated marker and a verified winner. There were 38 opponents and 72 rosters, with 30 games against the most frequent opponent.

| Search | Record | Average opponent rating¹ | Median time | 95th percentile | Maximum |
| --- | --- | --- | --- | --- | --- |
| Original eight | 55–45 | 1,456 | 1.42 s | 2.82 s | 3.65 s |
| Up to 24 | 47–53 | 1,466 | 3.29 s | 7.18 s | 10.58 s |

¹ Available opponent ratings only. The account started at 1,421, peaked at a recorded 1,595 and finished at 1,552. Three individual rating changes were missing. The peak belongs to the shared account.

The wider search scored eight percentage points lower. The approximate 95% interval across randomized cycles was −21 to +5 points. Grouping repeated opponents instead gave −19.4 to +3.2. For 33 common opponent-and-roster groups, weighting by the smaller game count per group reduced the estimated gap to −2.7 points. Matchup mix matters. Neither statistical check establishes a win-rate improvement or a definitive loss.

All 1,768 decision samples replayed with zero remapping and zero live fallbacks. All 696 regular challenger decisions used a reply limit of 24. All 336 forced replacements across both settings used the existing smaller time budget and an eight-reply limit. A limit is a maximum. Some worlds have fewer legal responses.

### Did the intervention work?

These are comparisons within the wider arm on the same positions, not differences between unrelated games.

| Observable unit | Original eight reconstructed during search | Actual 24 |
| --- | --- | --- |
| Both opponent slots | 366/488 (75.0%) | 429/488 (87.9%) |
| Opening pairs | 40/58 (69.0%) | 47/58 (81.0%) |
| Individual switches | 75/99 (75.8%) | 91/99 (91.9%) |

The original eight had 386/514 joint coverage (75.1%) in its own games. The wider search added 63 paired hits without losing any in its own games. A reply being present does not establish that the solver gave it an appropriate probability, that the value estimates were accurate or that the selected move improved. The experiment tests increasing width, not every possible approach to coverage.

### Related checks

The [rebuilt opponent pool](v5_coverage_pool.md) includes 133 form-specific rosters inferred from 470 games. In matched offline games the original won 73/96, width 24 won 66/96 and diverse eight won 67/96. Both candidate comparisons used the same roster draws. Offline width had 48 deadline fallbacks and the diverse run had none. Model opponents remained easier to anticipate than humans. Their baseline coverage on successful wider-search turns was already 91.6%, limiting what offline coverage can establish.

The [depth audit](v5_coverage_depth.md) found that on decisions changed by extra depth, sampled worlds containing the observed reply held 13 percentage points less probability mass on average. This association does not establish causation. Follow-up forecasts did not establish average harm. A useful next test is to measure the probability assigned to the observed replies on held-out human games and check whether the extra candidates change decisions for the right reasons. Keep the existing search and weights pending new evidence.

Live artifacts are in `runs/ladder-v5-coverage/{results.json,summary.json,ratings.csv}`. The replay screen is in `runs/v5_coverage/screen.json`. No deployment settings were changed.
