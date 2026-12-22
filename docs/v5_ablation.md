# Why V5 search results might change on Showdown

## Design

Compare three challengers separately against the original on a fresh shared schedule (seed 107260000). Each plays 96 pairs against the original. The same 48 development rosters each face the ladder team twice with both methods swapping sides. The fixed six-layer V5 C checkpoint, team preview, sampled worlds, random draws, two-turn search, deadline guard and matchup seeds are shared. Each method plays different games after the decisions diverge. These are repeated development matchups, so evidence of transfer requires a separate test.

| Method | Candidate selection | Future evaluation |
| --- | --- | --- |
| Original | Keep existing cutoff | Two turns |
| Width only | Remove cutoff | Two turns |
| Depth only | Keep existing cutoff | Average two and three turns for the best three candidates |
| Combined | Remove cutoff | Same selective extension |

The original keeps the top two, applies a 1% probability threshold with exceptions for distinct plans, and caps our choices at eight. Removing the cutoff leaves the eight-action limit, legality, opponent choices and policy bonus intact. The depth change includes both extending the three promising candidates and solving again over that shortlist. A deadline skip keeps the shallow answer. The gate for evidence of improvement is a lower interval above 50%, accounting for all three comparisons using Bonferroni intervals grouped by opposing roster. Recorded raw 95% intervals in individual summary files are descriptive.

Run `.venv/bin/python -m offline.v5_ablation MODE --shard N` with width, depth and combined, each with shards 0 and 1, then `--verify` per mode. The inherited field named selective means the challenger, including when testing width alone. Cross-check all treatment flags in saved decisions. The original Rust search source for the previous campaign is preserved in `runs/v5_ablation/frozen/rust_search.py`.

## Replay checks

- `offline/v5_transfer_replies.py` reconstructs opponent reply lists from player-visible information. Compare the fixed ladder team’s side of the previous 192 offline games with the 200 rated games. Apply the same public execution masks to both. A hit means at least one sampled world includes a compatible reply. Matching uses move identity and Mega status or switch destination, without targets. Joint coverage requires both actions in the same candidate. Unknown actions are excluded. Legal coverage checks the reconstructed worlds before ranking, then measured coverage among fetched and selected actions shows what ranking discarded. Search never sees the later execution labels. These are reconstructed rankings, not saved live tensors.
- `offline/v5_ablation_openings.py` compares four top preferences on matched first-turn rated positions using the shallow distribution recorded before each deeper solve. It uses fresh shared randomness without a live deadline. These replays can identify changes in move preference but cannot determine who would have won after a different move.

## New rated comparison

The separately authorized 270-game run uses the same account, team and checkpoint. Each 15-game cycle includes five consecutive games with each of original, width and depth. In each group of six cycles, the six possible orders occur once, shuffled with seed 20261220. There are three groups. The combined setting was tested in the earlier study and is excluded here. This design balances position in the cycle while the account rating and opponents change over time.

Use `.venv/bin/python ladder/v5_ablation_blocks.py --dry-run` to inspect the schedule. Run without the flag only for authorized public play. The program verifies and resumes the existing schedule. Each search stores its seed, the random generator state before move selection, action list, probabilities and selected index. Run `.venv/bin/python -m offline.v5_ablation_rated` to replay selections, compare each depth choice to its own shallow distribution using the same draw, and read postgame ratings.

Compare each score to original using the 18 within-cycle differences. Report approximate 97.5% percentile bootstrap intervals, adjusting for the two comparisons, by cycle and separately by opponent (50,000 draws). Estimate the difference in the subset with the same opponent and six-species roster in both treatments, weighting groups by the smaller game count. These diagnostics cannot control for unobserved team sets, opponent adaptation or rating carryover. A convincing positive live result should have a positive lower endpoint and survive the opponent sensitivity check. At 90 games per setting, small changes will remain uncertain.

## Replay and simulation results

| Offline comparison against original | Record | Score | Interval adjusted for three comparisons |
| --- | --- | --- | --- |
| Filter removed | 103–89 | 53.6% | 48.3–59.0% |
| Extra depth | 93–99 | 48.4% | 42.7–54.2% |
| Combined | 104–88 | 54.2% | 47.4–60.9% |

All 576 games passed independent playback. None of the intervals exclude a tie. The earlier 111–81 combined result used another seed on these development teams. The new combined point estimate remains positive but does not independently confirm the improvement.

The parallel run completed 1,206/1,284 depth extensions and 804/1,292 combined extensions. All other attempted extensions used their completed shallow answers. Because the combined treatment often skipped the extra turn, repeat the depth and combined panels with one worker each using `offline/v5_ablation_recheck.py`. This is a timing sensitivity check reusing the identical draws. Do not add those games to the sample as independent evidence.

Across 200 previous rated openings, removing the cutoff changed the preferred move in 24 cases, including 20 outside the original list. Extending only the filtered search changed 35. Together they changed 45. The depth change after removing the cutoff changed 40 of 200. These compare top probabilities before any random selection. They cannot establish counterfactual win rates.

| Opponent response covered | Offline | Previous Showdown |
| --- | --- | --- |
| Move | 1,773/1,864 (95.1%) | 2,180/2,354 (92.6%) |
| Voluntary switch | 115/117 (98.3%) | 213/267 (79.8%) |
| Both actions together | 810/906 (89.4%) | 905/1,204 (75.2%) |
| Both on turn one | 106/126 (84.1%) | 61/110 (55.5%) |

Of 299 missing rated joint replies, 55 were absent from all reconstructed legal choices, 48 more were lost before or during retrieval, and 196 more disappeared when selecting eight replies. The analogous losses offline were 79, two and 15. In particular, 92 of the 110 observable rated openings were covered before reducing the list to eight. This identifies a plausible failure of the opponent ranking against humans. It does not show that expanding the reply list wins more games or that either tested change caused the gap. The two changes tested here affect our actions and their evaluation. Neither directly expands the opponent shortlist.

[Team and opponent comparison](v5_transfer_audit.md) · [Search and implementation checks](v5_transfer_parity.md). Raw counts in `runs/v5_ablation/report.json` from `.venv/bin/python -m offline.v5_ablation_report`.

## Timing sensitivity and live outcomes

The lower-load repeat completed all 1,280 filtered extensions and 1,282 of 1,283 combined extensions. Depth alone again scored 93–99 (48.4%). Combined scored 108–84 (56.3%). This is consistent with a timing effect in the combined run. It reuses the earlier schedule, so it is not an independent confirmation. The evidence does not isolate an interaction between the changes.

The new ladder run finished all 270 rated games against 51 opponent names and 91 opposing rosters. Average opponent ratings below omit the five missing ratings. The account started at 1,405, reached its highest recorded finish of 1,515 after game 203 with width, then finished at 1,421. The prior run ended at 1,513. The difference between campaigns falls outside this experiment. All games have confirmed results. Games 155, 165, 167, 196 and 202 had a rated marker and winner but no individual postgame rating message. Leave those rating changes missing. The account's peak in this run cannot be attributed to one method.

| Method | Wins–losses | Win rate | Mean opponent rating | Median time | 95th percentile |
| --- | --- | --- | --- | --- | --- |
| Original | 50–40 | 55.6% | 1,409 | 1.41 s | 2.86 s |
| Filter removed | 45–45 | 50.0% | 1,399 | 2.27 s | 3.73 s |
| Extra depth | 38–52 | 42.2% | 1,403 | 2.18 s | 3.91 s |

The width difference was −5.6 percentage points (cycle interval −17.8 to +8.9, opponent interval −19.3 to +8.3). Depth was −13.3 points (cycle interval −27.8 to +2.2, opponent interval −29.3 to +2.8). Both comparisons include no difference. In common opponent-and-roster groups the gaps were −4.5 and −8.9 points respectively. Matched weights correspond to 42 and 34 games per setting, so this is a limited diagnostic. Excluding the most frequent opponent (30 games) leaves original 44–34, width 41–40 and depth 35–46.

Every recorded selection index was reproducible from its probabilities and random generator state. No remapping, deadline fallback or search fallback occurred over 2,364 decisions. Width considered 7.70 own candidates per regular turn versus 5.08 for the original. These averages come from different games. Depth completed all 671 regular extensions and changed 91 choices (13.6%) relative to the same shallow draw. The extra turn was skipped on 150 forced replacements under the shorter clock. The tested time limits allowed the full regular extension on the ladder.

Verified evidence is in `runs/ladder-v5-ablation/summary.json`, `ratings.json`, `ratings.csv` and the per-game traces. Keep original V5 C with original search. Test opponent reply selection next, especially simultaneous moves and switches in the opening. Require complete-game validation against different opponents before adopting a replacement.

## Independent check on the 270 new games

All 270 rated markers and winners matched the outcome log. There were no server error messages. Rebuilding the 1,930 regular decisions with `.venv/bin/python -m offline.v5_transfer_replies ablation` reproduced the coverage gap on new games. Among the 1,435 turns where both opponent actions could be identified, 1,340 were represented by legal choices, 1,277 remained among fetched candidates and 1,084 (75.5%) were present in the selected replies. First turns reached 96/167 (57.5%). Voluntary switches reached 208/277 (75.1%). See `runs/v5_ablation/replies/ablation.json`.

The original covered 337/448 joint replies (75.2%), width 342/481 (71.1%) and depth 405/506 (80.0%). Depth had the best observed coverage and the lowest win rate. These differences come from different game states and opponents. Missing human replies are a repeatable difference between simulation and the ladder, but cannot by themselves explain the ordering of these three methods. A controlled change to the opponent list would test whether addressing that gap actually helps.
