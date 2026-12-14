# Two high-regret ladder turns under both simulators

The largest modeled opening mistake, game A16 turn 3, disappeared when the reconstructed team used the ability that the replay actually showed. The other large difference, game A1 turn 1, shrank with more random draws. The two cases point to improvements in how search models the opponent's bench and how offline comparisons measure uncertainty.

## A16 turn 3: the bench ability changed the move order

The opponent switched in female Indeedee. In the public replay, Psychic Surge replaced Grassy Terrain with Psychic Terrain. Gardevoir's Hyper Voice knocked out Mega Salamence before our Rillaboom used Wood Hammer. The replay-based search audit instead preferred Grassy Glide and gave it a large edge.

All ten modeled setups assigned Own Tempo to the incoming Indeedee. The highest-weight setup reproduced the same incorrect sequence in the Rust simulator and the pinned Showdown simulator. Indeedee switched without changing terrain, Grassy Glide went first and knocked out Gardevoir before Hyper Voice. The modeled advantage persisted with two new groups of random draws.

Search generates full move, item and ability beliefs for active opponents. For a Pokémon without an assigned or revealed ability, the shared team builder falls back to the first listed ability in the game data. Female Indeedee's first listed ability is Own Tempo. The live replay's repository revision already had Psychic Surge on 809 of 826 records with a known ability (97.9%). The current input corpus has Psychic Surge on 1,068 of 1,089 (98.1%).

For an isolated test, we set only the incoming Indeedee's ability to the one the replay later revealed. No replacement teams, moves or items were supplied. Both simulators then started Psychic Terrain and Gardevoir moved before Grassy Glide, knocking out Salamence as in the replay. Grassy Glide's score advantage reversed in all three sets of draws. This intervention shows why the modeled score was misleading on that reply. It leaves open what the best order would be against the opponent's other possible replies.

The winning case A44 turn 1 had the same switch-and-Hyper Voice reply with different leads. All three setups that allowed that complete reply (35.7% of the sampled weight) also used Own Tempo. The same intervention restored Psychic Terrain there and shifted two-turn values by a smaller amount. Use a legal, form-specific prior when assigning abilities to potential switch-ins. Test the behavior on additional cases where the incoming ability changes terrain, weather, stats or move eligibility, and include positions where multiple abilities have meaningful support.

## A1 turn 1: the same random seed can give different damage rolls

In this loss, the opposing Sneasler used Protect. Our Sneasler's Close Combat was blocked. Mega Froslass left Gholdengo at 11% with Shadow Ball, and Make It Rain then knocked out Froslass. The alternative kept Shadow Ball and changed Close Combat to Fake Out into the same protected slot.

In one simulated draw under the highest-weight setup, both simulators blocked our Sneasler's move in both orders. Fake Out ran before Froslass attacked, whereas Close Combat ran afterward. With the same initial random seed for both orders, Shadow Ball in one simulation left Gholdengo at 3% and it used Make It Rain. In the other it rolled enough damage to knock out Gholdengo first. Pairing a starting seed controls the overall sample stream. Changes in action order can shift which event uses each draw.

The estimated advantage over Close Combat was +0.41 after the original four draws and shrank to +0.10 and +0.08 with the two independent 32-draw sets. The difference immediately after the current turn also shrank, from +0.33 to +0.05 and +0.04. B15 belongs to a group of two losses and three wins against diwthree with the same visible matchup and leads. In B15, swapping Fake Out for Close Combat into a protecting Heatran left the first-turn effects identical on all 680 Rust setup/draw pairs. The official simulator gave the same result for the 12 checked draws in the highest-weight setup, and the second-turn model difference was about −0.01.

Re-score opening comparisons with independent random draws before assigning large gains to an alternative. Keep first-turn effects visible beside the score after follow-up play so that different sampled damage, the network's evaluation and changes in the next choice can be inspected.

## Measured score differences

The score difference is the alternative minus the played order on a −1 to +1 model scale, after the next simulated turn. Each column uses fresh starting draws relative to the other columns, with both orders paired within each draw. The original column repeats the first audit.

| Case | Original four | Independent 32 | Independent 32 |
| --- | ---: | ---: | ---: |
| A16 loss, baseline Own Tempo | +0.557 | +0.504 | +0.580 |
| A16 loss, observed Psychic Surge | −0.032 | −0.014 | −0.030 |
| A44 win, baseline Own Tempo | +0.021 | +0.046 | +0.041 |
| A44 win, observed Psychic Surge | −0.001 | −0.008 | −0.011 |
| A1 loss, Fake Out into Protect | +0.411 | +0.102 | +0.078 |
| B15 win, Fake Out into Protect | −0.012 | −0.012 | −0.006 |

The baseline replays rebuild the player-visible prefix and match the saved state and legal moves. Executed reply labels and the ability revealed after the choice are used only in the retrospective comparison. All model scores use the same checkpoint and reply; weights are normalized over setups that admit that reply. The Showdown checks cover the immediate transition in the highest-weight scorable setup for each case. Four selected positions cannot measure how often the bench fallback matters or how much it affects win rate.

```sh
.venv/bin/python offline/md_loss_probe.py --out runs/roadmap_dec12/loss_probe/probe.json
.venv/bin/pytest -q tests/test_md_loss_probe.py
```

See the [90-game comparison](md_loss_analysis_20261212.md) for the original turn rankings and matched wins.
