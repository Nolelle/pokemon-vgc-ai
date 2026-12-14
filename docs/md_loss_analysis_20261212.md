# Where the Regulation M-D ladder losses began

The bot was already down more Pokémon than its opponent after turn 3 in 20 of 32 losses and 2 of 58 wins. This was also the clearest difference against the same player, roster and opening leads. The replays point to several explanations for individual swings. They support testing opening decisions under a wider range of damage rolls, move targets and opponent replies.

## Comparison

Analyzed all 90 logged battles in sessions `20261209T195951Z` (A) and `20261210T003620Z` (B), using the same team and v4f-sd2 Wave 4 checkpoint. The state bundles, traces and baseline audit matched for all 591 ordinary move decisions. The original 805 decisions include 90 previews and 124 forced switches. All had clock records, zero fallbacks and zero budget overruns. The reconstructed hidden-set estimates differed from the historical estimates on all 591 ordinary turns, so the modeled scores describe the current audit on historical public positions.

The primary comparison used each matchup with both outcomes, matched on opponent name and the six species visible at team preview. Seven matchups with five players contributed 14 losses and 24 wins. Within each player, each matchup's loss-minus-win difference is weighted by its number of assessable losses. Each player then receives equal weight. Dropping one player at a time shows whether any single player drives the result. Matching also on the opponent's two starting Pokémon retained 12 losses and 14 wins across eight matchups. The matching uses species and outcomes from these sessions. Moves, items, stat points, order selections and random damage rolls can still vary. Most battles lacked an exact comparison, so the first two columns show the entire cohort.

## Ranked opening patterns

Each fraction counts games with the pattern by the end of turn 3 over assessable games. Each battle reached the start of turn 4. The estimate is a percentage-point difference and the range shows sensitivity to excluding one opponent. With five matched players and multiple observed patterns, treat the numbers as descriptive.

| Opening pattern | All losses | All wins | Matched losses | Matched wins | Matched difference | Drop one player |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| More of our Pokémon knocked out | 20/32 | 2/58 | 10/14 | 1/24 | +63 | +54 to +71 |
| Network value fell at least 0.30 | 16/32 | 2/58 | 7/14 | 2/24 | +36 | +20 to +50 |
| One or more of our moves missed | 5/32 | 5/58 | 3/14 | 2/24 | +16 | −5 to +25 |
| We chose a voluntary switch | 14/32 | 28/58 | 7/14 | 12/24 | +12 | −5 to +28 |
| Costly reply omitted in a modeled setup | 5/32 | 3/50 | 2/14 | 1/23 | +10 | 0 to +13 |
| Our Pokémon prevented from acting | 5/32 | 10/58 | 2/14 | 2/24 | +8 | +2 to +10 |
| We took a critical hit | 5/32 | 7/58 | 3/14 | 3/24 | +7 | +1 to +9 |
| Reconstructed search pick scored at least 0.20 better than the played order | 2/32 | 2/50 | 0/14 | 1/23 | −5 | −6 to 0 |
| Played order scored at least 0.20 below a hindsight alternative | 7/32 | 7/50 | 4/14 | 6/23 | −6 | −7 to −1 |
| Complete reply missing from every legal modeled setup | 8/32 | 19/50 | 2/14 | 10/23 | −28 | −35 to −23 |

With the same opposing leads, the knockout deficit and value decline still showed differences of +58 and +63 points, respectively. The switch difference changed from +12 to −10. At the start of turn 1, the average value from the network alone was +0.36 in losses and +0.41 in wins. At the start of turn 4 those averages were −0.05 and +0.79. This points to recording how the position changes through turns 1–3. The knockout deficit measures the battle's state after those turns.

Search missed 15 of 165 assessable complete replies in losses and 29 of 203 in wins over the full games. In turns 1–3 it missed 8 of 67 in losses and 22 of 90 in wins. The analysis counts a complete reply as assessable when replay execution can identify both slots and at least one searched hidden-information setup allows the combination. Missing observations can come from an interrupted or unexecuted opponent action, so these denominators select a subset of turns. An assessable game had at least one such opening turn. A false flag means none of the assessed turns triggered it.

The simulated score ranges from −1 to +1. A costly omission requires the executed reply to score at least 0.20 below the worst searched response for the order we played, across all compatible targets in a particular setup. Eight opening turns triggered this in at least one setup and none triggered it in every scored setup. A turn can have a costly omission in one setup while covering the combination elsewhere. The bounds on order quality use the original audit setup weights, normalized across scorable setups. The hindsight alternative can change with each possible hidden setup or reply target. The reconstructed preferred order is one fixed choice generated before looking at the executed reply. Its score comparison still depends on that reply and the sampled outcomes.

## Turns to revisit

| Replays | Public events | What the decision analysis supports |
| --- | --- | --- |
| **B3 loss, B10 win vs diwthree, turn 1** | Same visible matchup, four brought, leads and played orders. The opposing Heatran protected in both. Our Sneasler missed Gunk Shot in B3. Primarina's Hyper Voice then landed two critical hits and knocked out both leads. Gunk Shot knocked out Primarina before it could act in B10. In B8, a win against the same visible opening, a Rillaboom switch kept both Pokémon alive that turn. | B3 had the second-largest value drop in a loss (−1.40) and the audit covered the opponent's reply. Re-score switch, attack and defensive alternatives across more random outcomes. Use B10 and B8 alongside B3. |
| **A8 loss, A36 win vs Cammy022, turns 1–3** | Same roster, opening choices by both sides, and our orders through turn 3. On turn 3, Garchomp's Stomping Tantrum knocked out Sneasler in the loss. Sneasler survived at 1 of 157 health in the win. | Both had identical modeled opening scores and a costly turn 1 omission in two of ten setups (13% of weight). That opening flag alone cannot distinguish these outcomes. Compare choices that reduce the chance of losing Sneasler on turn 3 while preserving ways to threaten Garchomp and Heatran. |
| **B26 loss vs Cammy022, turns 1 and 3** | Turn 1 hit the incoming Garchomp with Flash Cannon while Heatran protected. Turn 3, Mega Salamence set Tailwind before Blizzard knocked it out. Our Heatran also took a critical Earth Power. | Turn 1 had the largest adverse omission bound (+0.70 in one setup) and the same reply appeared in other setups. Turn 3 had a large simulated regret bound [0.63, 1.19]. The reconstructed Protect plus Heat Wave scored [0.13, 1.32] better than the real Tailwind plus Heat Wave against the observed reply. Test it against alternative replies and follow-up turns before treating it as better play. |
| **A16 loss vs Guest 259230, turns 2–3** | Whimsicott used Encore on Sneasler and Gardevoir knocked it out with Expanding Force. On the next turn Indeedee replaced Whimsicott and set Psychic Terrain. Gardevoir's Hyper Voice knocked out Salamence, and Rillaboom's Wood Hammer knocked out Gardevoir. | Encore plus Expanding Force was absent from search on turn 2, but target uncertainty left no costly-omission flag. Turn 3 had the largest early regret bound in a loss ([0.68, 0.68]) and the audit compared Grassy Glide with the executed Wood Hammer. Before trusting the size or preferred choice, audit Psychic Terrain and move order against the pinned Showdown simulator. There is no exact win control for this opponent and roster. |
| **B21 loss vs NonplayerH, turn 2** | Whimsicott used Encore on Sneasler while Glimmora's Power Gem knocked out Salamence. | The complete pairing was missing in all ten setups. The played-order regret bound [0.00, 0.39] leaves the better alternative unresolved under unknown submitted targets. Keep this as a mechanics and candidate coverage case. |
| **A1 loss vs SunRainCoach, turn 1** | Sneasler used Close Combat into Protect and Gholdengo's Make It Rain knocked out Mega Froslass. | The reconstruction preferred Fake Out into the same slot and that order scored +0.41 against the observed complete reply. Investigate why the simulated score moves so far when the alternative also targets the protecting Sneasler. |

The full ranked queue includes cases from wins. B7 had the largest loss-side value drop (−1.51, two knockouts and a critical hit on turn 1). The largest opening modeled improvement in a win was B15 against diwthree (the reconstructed search pick scored +0.35 vs the played order). Both kinds of examples help check whether a proposed fix would remove strong lines or merely change a replay score.

## Controllable decisions to test

1. **Opening order choice.** Compare exposure to two knockouts before the next decision across more plausible moves, targets and random rolls. Review B3/B10, A8/A36 and B7 first. Improvement should preserve progress in matched wins and reduce bad tails in fresh matched games.
2. **Team preview.** Five matches against the same SunRainCoach roster and Froslass/Regieleki lead brought the same four Pokémon. Leading Froslass with Heatran coincided with two losses, and leading Froslass with Sneasler coincided with three wins. Replay multiple possible opposing leads and use fresh seeds to test whether lead selection is the lever.
3. **Reply coverage.** Retain the observed Protect plus switch and Encore plus attack cases when testing search changes. Measure coverage jointly across both opposing slots, simulated downside, and displaced replies in wins. The aggregate coverage counts provide little evidence for adding a general preference for missed replies or any move-specific rule.

## Reproduction

```sh
.venv/bin/python offline/md_loss_analysis.py --out runs/roadmap_dec12/loss/analysis.json
.venv/bin/pytest -q tests/test_md_loss_analysis.py tests/test_md_reply_comparison.py
```

The JSON records input hashes, exact win controls by battle ID, turn evidence, how much modeled weight a case represents, and the full turn rankings. See the [decision audit](md_search_evaluation.md) for how the search journal was generated.

The [paired simulator probes](md_loss_probe_20261212.md) test the two high-regret cases and two winning controls.
