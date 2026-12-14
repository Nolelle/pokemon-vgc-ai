# V5.3 decision audit and V5.4 plan

**Keep the current champion.** Move-order history can swing individual games in either direction. The average advantage did not survive a second sample. No new training, search, reserved evaluation or public play was used.

## What changed

On December 14 we reproduced the archived 100,000-game checkpoint diagnostic on 256 development games. Every replayed decision had to match the seat, observation, legal masks and recorded action legality. The 143 changed rows came from 106 games. A second draw of 256 games on the same development pool gave 115 changes in 86 games. Teams can recur.

We forked the simulator before either choice, kept the hidden state fixed and played both candidates to the end 32 times per reply condition. Each pair shared simulator seed, initial opponent reply and later action draws by seat and request. The original champion played both sides after the decision and provided sampled replies. Recorded replies came from the original trajectory. Identical-action controls gave identical outcomes. These estimates concern a single intervention with champion follow-up. They cannot establish V5.3's live strength.

| History advantage in percentage points | Sampled replies | Recorded replies |
|---|---:|---:|
| Original 143 | +0.74 | +1.25 |
| Fresh 115 | −0.90 | −0.95 |
| Combined 258 | +0.01 | +0.27 |
| Approximate 95% interval grouped by source game | −2.00 to +2.02 | −2.19 to +2.72 |

With sampled replies the original 143 split 48 better, 50 worse and 45 equal. Across both draws, 87 improved, 95 worsened and 76 tied. Finite repeats make those counts noisy. Each decision gets equal weight. Intervals account for repeated decisions in a game but not reuse of teams or training seeds.

## Why the pair matters

The original diagnostic measured the second choice given the recorded first action. When the first ranking changed we instead recomputed the legal partner choice for each new first action. We then rescored every row with history allowing each policy to choose both actions greedily. In the original sample 16 differences vanished and eight emerged, giving 135 changed pairs. The fresh sample gave 119. We reused outcomes only for identical choices at the same root. Across 254 pairs the sampled effect was −0.09 points (−2.15 to +1.98), recorded +0.63 (−1.79 to +3.04). These analyses overlap.

Among the 129 changes to the first slot, including changes to both, the sampled effect was −2.45 points (−5.32 to +0.43). For the 125 second-only changes it was +2.35 (−0.75 to +5.45). The second slot knows the first action. Different positions enter these groups, so the split cannot identify the cause. Both gains and losses can be large. Sixteen greedy pairs gained at least 25 points in each half of the sampled repeats and 16 lost at least that much in both halves.

### Two examples from the original draw

- Row 1678, game 194, turn 3. With history, Raichu switched to Sinistcha. Without it Raichu used Zap Cannon into Talonflame's Protect and fainted to High Horsepower in the recorded example. The switch scored 30/32 versus 15/32 under sampled replies.
- Row 4510, game 177, turn 8. Heatran had just protected. With history it attempted Protect again. Without it Heatran used Heat Wave. The repeat Protect line scored 13/32 versus 28/32 under sampled replies. An order signal alone cannot tell us the payoff of delaying an attack.

These are selected examples. Masking history identifies a choice change but cannot reveal the network's internal reasoning.

## V5.4 experiment before scaling

1. Freeze V5.3 and use training rosters to collect legal two-Pokémon choices. For each of two candidate first actions, score several legal partner responses. Hold opponent replies and random draws common across candidates. Store only public observations and action features as scorer inputs.
2. Fit a small scorer to predict differences in terminal points between complete pairs. Include partner move, target, switch, action history and observed order. Compare against predicting equal outcomes and a version with order hidden. Check whether choosing a first action after considering partner responses helps.
3. Freeze the scorer and compare against unchanged V5.3 on two fresh development schedules. Require lower held-out prediction error than the equal baseline, a positive lower 95% bound on paired terminal improvement and the same direction on the second schedule before longer training. Then test complete games against matched V4 and the champion. If the predictor fails, investigate outcome noise and coverage before adding compute.

## Reproduction

Run with the project environment in order.

```sh
.venv/bin/python -m offline.v53_audit
.venv/bin/python -m offline.v53_greedy
.venv/bin/python -m offline.v53_examples
```

Local runs/v53_mac/audit_12185000 and audit_12185001 contain plans, per-decision choices.csv, results arrays, summaries and greedy comparisons. The first folder also has traces.json for illustrative first resolutions. The combined summaries pool both draws with distinct game IDs. The 258 original comparisons and 26 additional pairs used 36,352 terminal continuations excluding controls.
