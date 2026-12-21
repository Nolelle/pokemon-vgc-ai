# Can a better opponent forecast win more rated games?

The fixed comparison uses the same six-layer V5 C checkpoint, team, turn budget and account for 400 rated Regulation M-D games. Each of 20 randomized cycles contains a five-game block per setting. Within cycles, every setting takes each position five times and precedes every other setting five times across the campaign. The allocation is frozen in the [runner](../ladder/v5_calibration_blocks.py). The local smoke tests use four separate servers in parallel. Public games run serially on the same account.

| Setting | Maximum opponent replies | Probability exponent | Worst-case weight |
| --- | ---: | ---: | ---: |
| Original | 8 | 1 | 50% |
| Calibrated 8 | 8 | 0.10 | 50% |
| Calibrated 24 | 24 | 0.15 | 50% |
| Adaptive 8 | 8 | 0.10 | Varies |

[Earlier games](v5_diagnose_priors.md) supplied the two fitted exponents. Raising the selected probabilities to a power below one and renormalizing reduces overconfidence. The adaptive setting uses one minus the largest calibrated reply probability within each possible hidden team state, averaged using the search weights for those states. This is an experimental rule. Several target choices can represent the same move, so the measure also reflects the number of targets.

## Decision criteria

Compare the share of available points, counting ties as half. Estimate uncertainty by resampling whole cycles, using 98.33% intervals for three comparisons against the original. Check sensitivity by resampling opposing accounts and separately comparing shared opponents and rosters. A positive interval with consistent opponent checks and safe clock behavior would support a follow-up confirmation. A shared rating peak cannot be assigned to a single setting. At 100 games per setting, small effects can easily go undetected.

Score raw and applied forecasts on the same turns with both opposing actions observable, combining target variants. Lower Brier loss means less squared probability error. Separately replay the recorded random draw with the raw forecast and fixed 50% defensive weight on exactly the same payoff matrix. This isolates the change in choice at fixed width. For 24 replies the shadow also uses 24, and for adaptive search the comparison changes both confidence and defensive weight. These replays cannot tell us who would have won after an alternative choice.

## Rated result, December 21

Calibrated eight is the strongest follow-up candidate. It won 10 more games than the original at nearly the same speed. The uncertainty still includes no improvement. Leave the production default and training unchanged.

| Setting | Record | Difference in win percentage points (98.33% cycle interval) | Raw → applied Brier | Changed regular choices at same width | Median / 95th percentile seconds |
| --- | --- | --- | --- | --- | --- |
| Original | 47–53 | Reference | 1.154 → 1.154 | — | 1.31 / 2.42 |
| Calibrated 8 | 57–43 | +10 (−4 to +24) | 1.067 → 0.890 | 73/676 | 1.33 / 2.50 |
| Calibrated 24 | 54–46 | +7 (−9 to +25) | 1.097 → 0.871 | 86/677 | 2.98 / 6.22 |
| Adaptive 8 | 47–53 | 0 (−16 to +17) | 1.125 → 0.899 | 111/717 | 1.34 / 2.50 |

All three paired error reductions excluded zero in 95% intervals resampling battles. The 24-reply forecast included the executed pair on 411/463 observable turns, versus 334/464 for calibrated eight on different games. Its wider coverage cost more decision time. The adaptive rule assigned an average 76.7% weight to the worst case. It changed the most choices without gaining wins overall. No fallbacks occurred across 3,393 verified decisions. One 24-reply shadow comparison was unavailable. Forecast scores cover visible executions, with targets merged, on different sets of played turns. They cannot establish which specific changes caused wins.

There were 41 opposing accounts and 75 distinct rosters. The most frequent account played 139 games. Excluding it leaves calibrated eight at 35/63 (55.6%) and the original at 30/65 (46.2%). Matching accounts and rosters gave a weighted +11.1 points across 18 shared combinations. Resampling whole accounts gave a wider interval of −9.5 to +34.4 points for calibrated eight. Its first and second halves scored 30/50 and 27/50 versus 23/50 and 24/50. These are overlapping sensitivity checks. A fresh two-setting test across more opponents would be needed to confirm the lead.

The shared account started at 1,404, peaked at 1,777 after game 321 (calibrated eight, 1,759 → 1,777), and ended at 1,653. It finished 24 games at or above 1,700. All rating messages were present and consecutive.

## Verification and reproduction

After 270 games the parity check stopped the next block when Showdown removed the previous M-C formats and retargeted aliases. An isolated checkout in `runs/v5_calibration/synced` ran the standard sync against `runs/v5_calibration/simulator`. Version 80f356529 replaced 71f3f3178. Only catalog origin metadata and the corresponding checksum changed in exported data. After restoring the local test roster fixtures, all three gates passed. The [continuation](../offline/v5_calibration_resume.py) checked the original prefix, identical search inputs and the remaining 26 blocks before running 130 more games.

Use `.venv/bin/python -m offline.v5_calibration_combined` from the main checkout to validate both segments and reproduce `runs/ladder-v5-calibration/combined.json` and `combined.csv`. The individual segment logs and manifests remain separate. Earlier single-segment outputs are partial. The main checkout retains its old simulator pin and will need a normal sync before future public play.
