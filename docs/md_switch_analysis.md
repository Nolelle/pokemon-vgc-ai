# Opponent switches in the Regulation M-D decision audit

December 11, 2026. The move-diversity trial covered three fewer individual switches and one fewer complete switch reply than the baseline. The missing cases come from three places. The replay labeler omitted some voluntary-looking switches, some destinations were unavailable in the sampled battle setups, and some legal replies were left out of the search. Each needs a different measurement.

## What the replay shows

The two audits replayed the same 591 turn decisions from 90 battles. Their journals label 65 opponent switches across 63 turns. The label identifies the **incoming** team member and the acting slot. The outgoing Pokémon is the occupant of that slot immediately before the switch. A read of the public battle messages confirmed all 65 labels and recovered their outgoing Pokémon, including previously evolved Mega forms. The records show executed switches and separately observed partner actions, without exposing the opponent's submitted order or original move target. Replacements after a faint, pivot moves that bring in a teammate, and forced switches are outside these turn-choice counts. The first session is `20261209T195951Z` and the second is `20261210T003620Z`.

The public messages also show eight likely ordinary switches that the journal labels as unknown. In seven cases Grassy Surge set terrain after a different Pokémon switched in. In one case Snow Warning set snow. Each concerned an occupied opposing slot, and the switch happened before any move, blocked move, Mega Evolution or faint that turn. Five were Incineroar switching to Archaludon. The others were Mega Golisopod switching to Politoed or Rillaboom and female Indeedee switching to Basculegion. The current labeler stops accepting opening switches after any effect line, which guards against reactive switches but also excludes these interleaved entry effects. Checking the saved reply columns directly, the baseline, earlier move-diversity trial and all three new variants included the matching slot and destination for all eight cases in at least one setup. The journals lack labeled legality counts and modeled costs for these cases. Keep them separate from the 65 confirmed labels.

## Where coverage was lost

A setup is one simulated version of the opponent's hidden team and moves. A switch or pair is covered when the search tested it in at least one setup where it was legal. The individual switch counts use the destination and slot. A complete reply also requires the other slot's move, Mega choice, switch or pass in the same search entry. Different possible move targets are treated as compatible.

| Individual switch coverage | Baseline | Move-diversity trial |
| --- | ---: | ---: |
| Labeled | 65 | 65 |
| Legal in at least one searched setup | 58 | 58 |
| Covered in at least one legal setup | 46 | 43 |
| Covered in every legal setup | 33 | 30 |
| Legal switch and setup combinations covered | 290/399 | 268/399 |
| Legal switches omitted in every setup | 12 | 15 |
| Omitted switches with a different destination considered for the same slot | 5 | 5 |

All seven switches unavailable in every searched setup would have brought in a Pokémon making its first appearance in that battle. Pelipper accounted for three. The other four were Whimsicott, Golisopod, Regidrago and Latias. Another 29 switches were legal in only some setups. That points to checking how the search samples the opposing bench. The journals contain counts of legal choices and the selected replies, so they cannot explain why each unavailable destination was missing.

The trial lost all coverage of three switches previously represented in at least one setup. In the first session, game 31 turn 3 and game 55 turn 3 both involved Sneasler switching to Rillaboom. In game 56 turn 3, Sneasler switched to Heatran. The trial gained no individual switch coverage.

| Labeled reply | Labeled turns | Legal in at least one setup | Baseline covered | Trial covered |
| --- | ---: | ---: | ---: | ---: |
| Move and switch | 54 | 48 | 31 | 30 |
| Double switch | 2 | 2 | 1 | 1 |
| Switch with the other action unknown | 7 | — | — | — |

Of the 50 legal complete replies containing a switch, the baseline omitted 18 and the trial omitted 19. In each audit, five omitted pairs had both actions searched separately in the same legal setup. In the first session's game 55, the baseline considered Kingambit switching to Dragonite and Sneasler switching to Rillaboom separately, while the trial dropped the Rillaboom switch entirely. Both methods covered the other labeled double switch. The trial gained Pelipper switching to Basculegion alongside Electro Shot in the second session's game 28 turn 1. It lost Protect alongside the Rillaboom switch in the first session's game 31 turn 3, and Fake Out alongside Mega Froslass switching to Heatran in the second session's game 29 turn 2. Both components of the last pair remained covered separately.

## Modeled consequences

A turn is flagged when an omitted observed pair scored at least 0.20 below the worst reply the search considered for its preferred play, across every compatible target in a given setup. The modeled score runs from −1 to +1. Each audit had four flagged turns among 50 with scores. Three came from the same opening pattern, Protect alongside Froslass switching to Garchomp. Both methods covered that pair in other setups, and the three games included both wins and losses.

- **Second session, game 19 turn 4.** Both searches omitted Mega Gengar switching to Archaludon alongside Protect in all three compatible setups. The baseline flagged all three, with a gap of 0.40 to 0.59. Its preferred Heat Wave plus Close Combat trailed the best tested play against that pair by 0.27 to 0.44. The actual Earth Power plus Close Combat play matched the best tested play in each setup, and the bot won. The trial's flag disappeared because other tested replies lowered the comparison score. It still preferred the same play, with the same modeled scores against the observed pair.
- **First session, game 31 turn 3.** The trial dropped Sneasler switching to Rillaboom alongside Protect. It flagged one of the three compatible setups with a 0.36 gap. That setup had less than 1% of the original setup weight. Both methods preferred the same Close Combat plus Fake Out play, which the bot used in a loss.

The flags measure how surprising an observed reply was to the chosen search columns. Their values depend on the sampled setup and the other considered replies. They do not count wins gained or lost. Five preferred plays changed across the 63 switch turns. The switch coverage results support keeping likely combinations in a future matched test and measuring bench sampling separately.

## Reproduce

```sh
.venv/bin/python offline/md_switch_analysis.py runs/md_decisions.jsonl --state-replays runs/ladder/state-replays
.venv/bin/python offline/md_switch_analysis.py runs/md_reply_trial.jsonl --state-replays runs/ladder/state-replays
```

The script reads one saved audit at a time and prints its counts and per-turn evidence as JavaScript Object Notation (JSON). The optional replay directory confirms the labeled destinations and outgoing actors and lists uncounted opening-switch candidates for review. The script also accepts audits that saved coverage without simulated score comparisons.
