# V5 C public opponent-reply coverage

The search considered moves far more reliably than voluntary switches. Across 100 rated V5 C search battles, a compatible opponent move appeared in at least one reconstructed shortlist in 92.0% of observable cases. Switch destinations reached only 69.7%, and complete two-slot action tuples reached 72.4%. Both incomplete hidden-world reconstruction and shortlist ranking contributed. Keep the current policy and investigate reply selection on matched positions before changing live behavior.

## Reconstruction

The source is `runs/ladder-v5c-ab/ladder.jsonl` and its 100 Arm C state replays and traces. The study loads the verified V5 C 1.5M checkpoint and recreates each player's request prefix through its saved observation cutoff. It feeds `ContextOrder` the same player-visible protocol as the live agent. No true opponent sets, later moves, eventual choices or winner enter policy ranking. The replayed state, legal action and belief hashes match all 795 analyzed regular move decisions. Three of 798 regular requests used the clock-only fallback and are excluded. The 166 own forced-switch requests and 100 team previews are outside this regular-turn comparison.

The live runner's nominal matrix settings are ten sampled public worlds, eight action columns and 24 fetched joint orders. All 795 included traces have a 10-second move budget, no `budget_trimmed` flag and the `rust-search` mode. The initial five games did not save their complete command settings. We retain them using the inferred defaults and separately check the 95 resumed games.

`offline/v5_reply_study.py` executes the original `search_public_rust` implementation, captures the 24-pair ranking call and the opponent choices actually submitted at the first fork, and stops at the first rollout batch. This runs the real legal filtering, prior pruning and diversity reserve rather than reimplementing them. The ranking-only run uses one simulation seed because the candidate construction is independent of simulation draws. The separate full-kernel check uses four draws, the nominal 2,000 solver iterations and the original two-turn backend. It matched the exact ordered opponent candidate list in all 24 selected decisions, sampled from distinct games with 12 observed switch turns and 12 other turns. A test replacing all future messages after the first move cutoff also recovered identical candidates in all ten sampled worlds.

The 795 decisions generated 7,702 worlds. The later protocol provides conservative action labels using the existing replay supervision masks. We match an executing move's identity and Mega flag, or a voluntary switch's destination. Targets are omitted because submitted targets and prevented or redirected actions cannot always be recovered. We mask 206 ambiguous or unobserved slots. Both slots have compatible execution labels in 601 decisions. An eight-column joint reply covers a label only if both slot identities match in the same world and column. A pass represents a slot that did not require an action. The original live traces did not persist the per-world candidate lists, so all measured candidate coverage is offline reconstruction using CPU inference, and exact identity with every live GPU ranking is unverified.

## Where observed actions disappear

The table counts labels for which at least one world contains the action identity. The final column averages the retained probability mass of worlds with a selected compatible reply over the observed labels. This is useful because coverage in a tiny-weight world is weaker than coverage across most of the model's hypotheses.

| Public label | Observed | Legal in any world | Fetched top 24 | Selected top 8 | Mean selected world mass |
|---|---:|---:|---:|---:|---:|
| Move identity and Mega flag | 1,151 | 1,114 (96.8%) | 1,110 (96.4%) | 1,059 (92.0%) | 81.8% |
| Voluntary switch destination | 122 | 114 (93.4%) | 104 (85.2%) | 85 (69.7%) | 39.6% |
| Complete two-slot tuple | 601 | 566 (94.2%) | 532 (88.5%) | 435 (72.4%) | 55.2% |
| Empty-slot pass | 111 | 111 (100%) | 111 (100%) | 111 (100%) | 100% |

Of 37 omitted switch destinations, eight appeared in no sampled opponent roster, ten were legal in at least one world but did not appear in the 24-pair fetch, and 19 passed the fetch but were removed by the eight-column selector. On average, compatible switches were legal in only 63.0% of retained world weight and reached 39.6% of selected world weight. For moves, 33 were absent from the simulated request in all sampled worlds, four appeared in a request but had no compatible legal pair, four were omitted in the initial fetch, and 51 were lost at final selection. Joint labels have a greater combinatorial burden. Thirty-five were absent from all legal worlds, 34 were missed at fetch and 97 at final selection.

The resumed-only switch coverage is 84/120 and the joint coverage is 410/571, close to the pooled estimates. Switch coverage is 39/52 in wins and 46/70 in losses. This association includes opponent and battle-state effects. It cannot identify what our unplayed decisions would have achieved.

## Matched control

The candidate ranking uses the action policy from the reconstructed opponent's perspective. V5's three-class switch/move/pass auxiliary head is **unused** by the current reply selector. Consequently improving that head alone would require a separately evaluated way to influence the actual selection.

For the same 24 positions, a second rank call enumerates the full factored joint mask, filters through the engine's legal choices, and measures wider coverage. We also test an eight-column diversity control that reserves the two highest-prior orders, then greedily admits new slot-specific move or switch-destination identities. The wide and top-24 versions both use the original policy ranking and cannot see observed reply labels. A V4 comparison uses the same V5-reconstructed boards and hidden hypotheses, cropping the history features to the V4 observation width before running V4's original candidate ranking. These are coverage controls, not outcome comparisons.

| Sample label | V5 original | Top-24 diversity | Full-rank diversity | Any full-ranked pair | V4 original |
|---|---:|---:|---:|---:|---:|
| Moves (25) | 25 | 25 | 25 | 25 | 24 |
| Switches (12) | 9 | 11 | 12 | 12 | 11 |
| Joint tuples (18) | 13 | 11 | 12 | 18 | 16 |

The full-rank diversity selector gained three switch identities on the matched sample without losing a previously covered switch. It gained two and lost three complete joint tuples. More switch coverage can crowd out other relevant joint responses. The control sample is deliberately enriched for switch turns, so its absolute rates are descriptive for those positions.

The same ranking-only controls were then applied across all 795 usable positions. The original V5 candidate lists were identical in every repeat, and the full factored ranking covered every observed identity that was legal in the sampled worlds. This distinguishes candidate budget limits from a persistent legal-action mapping gap on the scored labels.

| Public label | V5 original | Top-24 diversity | Full-rank diversity | Any full-ranked pair | V4 original |
|---|---:|---:|---:|---:|---:|
| Moves (1,151) | 1,059 | 1,108 | 1,114 | 1,114 | 1,059 |
| Switches (122) | 85 | 103 | 111 | 114 | 88 |
| Joint tuples (601) | 435 | 467 | 417 | 566 | 441 |

At the same eight-column limit, top-24 diversity gained 49 moves and 18 switches without losing any previously covered move or switch labels. It also gained 53 and lost 21 complete tuples, a net gain of 32. Mean selected-world switch coverage rose from 39.6% to 53.3%, and joint coverage rose from 55.2% to 56.7%. Full-rank diversity covers more individual moves and switches and loses a net 18 joint tuples, which demonstrates the cost of maximizing individual action coverage too aggressively. V4 on the same boards adds three switch labels and six joint labels to V5's counts, with the same move coverage. The shortage of switches is therefore visible in both checkpoints under the shared candidate selection algorithm.

## Reproduction and next decision

```sh
.venv/bin/python -m offline.v5_reply_study
.venv/bin/python -m offline.v5_reply_study --sample 24
.venv/bin/python -m offline.v5_reply_study --wide-scan
.venv/bin/python -m offline.v5_reply_study_summary
.venv/bin/pytest -q tests/test_v5_reply_study.py tests/test_v5_live_ladder.py
```

Results are saved under `runs/v5_reply_study/`. `summary.json` pins the saved ladder log, checkpoint, state replay and trace hashes. The 24 full-kernel checks, the 795 reconstructed belief hashes, and the masked public execution labels provide the key validity checks. The coverage audit alone cannot show an increase in match win rate. The top-24 eight-column diversity selector is the concrete next challenger because it improves both switch and overall joint coverage at the original candidate evaluation width. Evaluate it with the same own alternatives, world hypotheses, seeds and search computation. Inspect the 21 lost joint labels, compare unregularized branch values, and require successful independent paired matches before any live adoption.

## Which turns explain the net gain?

Among 63 turn-one positions with both opponent actions observable, the original list covered 37 and the varied list covered 38. The varied list gained four and lost three. On the remaining 538 positions, coverage rose from 398 to 429. Across all turns, 34 gains and 14 losses involved two moves. The remaining 19 gains and seven losses involved a move and a switch. These are action identities with move targets omitted. The forecast-based alternative is evaluated in [the cross-study analysis](v5_depth_replication.md).

A change focused only on the opening would miss most of this difference. The opening trial measures a turn-one decision, so it cannot settle the later-turn question.

## Paired opening outcome check

I tested that proposed selector on the [192 fixed opening positions](v5_opening_study.md). The alternative keeps the first two ranked replies, then selects from the same 24 fetched opponent orders for additional move and switch identities. Both sides retain the eight-choice limit. The simulator used the same four sampled worlds, two draws and one-turn rollout setting as the earlier opening study. We changed only the opponent root ranking in an isolated offline experiment.

All 192 opening observations and own candidate lists matched the original. Eight sampled incumbent searches reproduced the original choice. The original policy, second choice and incumbent search outcomes were reproduced exactly for all 12 repeats per opening, including opponent opening replies and random seeds. Counting duplicate orders once, 5,520 branches reached terminal outcomes.

The new selector changed 38 of 192 opening choices. Score went from 71.27% to 70.44%, a change of −0.82 percentage points (approximate 95% interval −2.57 to +0.92, clustered by 48 opposing rosters). Twelve openings improved, 17 worsened and 163 tied on mean score. This gives no evidence for changing live openings. Later-turn decisions remain the better target for a matched outcome study.

Run `.venv/bin/python -m offline.v5_opening_diversity` after the opening study. The result is saved to runs/v5_opening_diversity/result.json.
