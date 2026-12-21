# V5 turn-one opening study

The public ladder sample raised a question about the Froslass/Sneasler and Salamence/Sneasler leads. V5 C with search won 26 of 32 games with the first lead and 10 of 31 with the second. V5 C without search won 9 of 33 and 17 of 33 respectively. Those games faced different human opponents and could have different reserves and later choices. The matched offline study asks whether turning on public search changes the eventual win estimate from the **same** turn-one position.

## Experiment

Use the frozen original ladder V5 C checkpoint and packed ladder team. Take all 48 expanded development rosters from the disjoint evaluation pool. Keep the final holdout unused. For each opponent roster sample two team previews with a fixed parent policy, with our seat swapped between those two samples. Compare these two opening packages:

- Froslass/Sneasler, with reserves selected by the highest parent-preview score conditional on those two ordered leads.
- Salamence/Sneasler, with reserves selected by the same method conditional on its ordered leads.

The opponent's team preview, lead and initial simulator seed remain identical across the two lead packages. Reserves may differ between packages, which is part of their opening configuration. For every fixed opening, select four candidate actions before sampling any terminal outcome: the first and second joint actions according to the raw V5 policy, and the selected public search action with four and eight candidates. The raw policy requests the top four joint actions and selects the first, matching `ladder/run_ladder.py`. The two search treatments use the same four public worlds, two future-draw seeds, 2,000 solver iterations and one extra rollout turn. The resumed rated ladder used ten worlds and four simulation draws, so this compares candidate breadth under a smaller fixed computation budget.

Search uses the player's parsed public battle view, own packed team, per-seat `BattleMemory` and `ContextOrder`. The public mirror cannot use the actual simulator's hidden sets. Only the final translation of the selected choice uses the actual own-seat legal request; incomplete mappings fall back to the raw choice and are counted. The search must leave the original opening unchanged. Choices are frozen before independent terminal seeds are generated.

Branch each fixed opening 12 times with independently seeded simulator randomness and policy uniforms. Sample the opponent's initial response once per repeat from its own observation using the frozen V5 C actor. It is applied identically against all alternatives, before this actor sees our first-turn choice. In every continuation, both seats use the same frozen stochastic V5 policy, each with its own observation and public history. Action uniforms are paired by seat and request index. Candidate branches that choose the same order are simulated once and share an outcome. The first-resolution faint counts provide a separate opening diagnostic. The terminal win score is the primary outcome.

The evidence checks require legal actions, identical original and forked observations, unchanged opponent preview and opening seed across lead packages, and identical results for duplicated orders. The report independently regenerates both schedules, the root-selection draws, win-point summaries and opponent-roster-clustered approximate 95% intervals. The between-package contrast includes reserves and therefore measures the tested configuration as a whole. A cross-fit hindsight candidate selector uses half of the terminal repeats to choose and the other half to score; this is a diagnostic of candidate headroom and uses information unavailable in live play.

## Run and verify

```sh
.venv/bin/python -m offline.v5_opening_study --out runs/v5_opening_study/main
.venv/bin/python -m offline.v5_opening_study_report runs/v5_opening_study/main
```

The script enforces the existing three readiness gates and the original ladder checkpoint digest, runs only local battles, and creates a fresh output directory. The plan and result JSON contain the opening and independent terminal draws, candidate wires, public search probabilities, outcome arrays and uncertainty summaries. The report explains the comparison and its limitations. The two focused tests check the lead pairing and candidate-order independence of terminal branching.

No human counterfactual can be recovered from an unplayed turn. These results are specific to the frozen actor, team, selected development rosters and tested search budget. Positive or negative evidence should inform a subsequent preview/search experiment, with real ladder validation after the normal release gate. The final holdout, training and live behavior remain untouched.

## Verified result

The primary run completed all 192 openings, 2,304 paired repeats and 5,412 distinct terminal battles. Both search widths had zero fallback roots. The data and independently regenerated report are in `runs/v5_opening_study/main/results.json` and `runs/v5_opening_study/main/report.md`. The Mac spent 169.9 seconds selecting opening choices and 37.5 seconds running the terminal continuations.

| Lead package | Policy | Next-ranked policy action | Search width 4 | Search width 8 |
|---|---:|---:|---:|---:|
| All openings | 70.31% | 67.14% | 71.57% | 71.27% |
| Froslass/Sneasler | 71.44% | 70.14% | 72.92% | 72.66% |
| Salamence/Sneasler | 69.18% | 64.15% | 70.23% | 69.88% |

- Four-candidate public search gained 1.26 percentage points over the policy (approximate matchup-clustered 95% interval −1.01 to +3.52). Eight-candidate search gained 0.95 points (−1.81 to +3.72). The gain from widening four to eight was −0.30 points (−1.97 to +1.36).
- Search at width four gained 1.48 points for Froslass/Sneasler and 1.04 points for Salamence/Sneasler. Their difference was +0.43 points (−3.66 to +4.53). At width eight the corresponding difference was +0.52 points (−3.93 to +4.97). The lead-specific human-ladder association did not reproduce in this turn-one experiment.
- Width eight changed 42 of 192 choices relative to width four, and selected a pair outside the raw top four in 18 openings versus five at width four. The extra variety did not produce a confirmed scoring gain at this world/draw budget.
- Choosing among the tested alternatives using one half of the terminal repeats and evaluating on the other half gained 3.86 points (1.22 to 6.51). This indicates useful alternatives are present in the tested candidate set. The hindsight selection itself depends on privileged terminal simulation evidence.

Keep the existing preview and search width while investigating whether public-state evaluation can more reliably identify the better alternatives. The study supports further work on choice quality rather than a lead-specific rule. These are model-versus-model terminal estimates, with uncertain differences and a lower world/draw budget than the resumed ladder configuration.
