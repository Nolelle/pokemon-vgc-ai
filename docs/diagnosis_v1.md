# Why does the bot lose ranked games? Diagnosis, 21 December 2026

**Best-supported explanation: the practice opponents are easier than real ones.** From real
ranked positions, simulated games against our own policy are won 55% of the time; the real games
were won 35%. The gap is largest in even positions and absent once the bot is clearly ahead.
Training, search and offline tests all rely on this opponent.

No training, ranked games or bot changes were made. Intervals are approximate 95%.

## Recommended fix

Build a more human-like practice opponent from the 20,676 public replays already saved for this format, and accept it only if it passes the
trust checks below. Then train or tune against it. Until one passes, do not use offline win rates
to choose picks or search settings.

## 1. Team picking: unanswered

Thirty rosters met at least 10 times were rebuilt with real openings, stats inferred from damage
seen in the earlier half of games, and recorded first-turn moves (the single planned repair).

| Check (600 full-search games) | Needed | Got |
|---|---:|---:|
| Weak rosters score lower than the rest | 15 points | 29, pass |
| Rank correlation with later ranked results | 0.50 | 0.61, pass |
| Worst roster's usual lead: bot win rate | at most 25% | 44% (4/9), **fail** |
| Same games: Froslass knocked out on turn one | at least 80% | 67% (6/9), **fail** |

The 6,000 quick games (92 with that lead) also failed: 34% and 53%, with correlation 0.49. The bot
won 56% of full-search practice games against the 15 weak rosters and 18% of the real ones. The
90-pick screen was therefore not run. The bot made the same pick every time against each repeated
roster, so saved games cannot answer this either.

## 2. Skill report

266 games, at most three per account, 142 accounts, 1,927 positions reached by the ranked bot.

| Skill | V4 A | V5 C | V5 C + search | Verdict |
|---|---:|---:|---:|---|
| Picking | – | – | – | not measurable |
| Right when at least 80% sure of the reply | 35% | 31% | 31% | **weak** (bar: 60%) |
| Real reply on its list (24 / 8 replies) | 86% / 72% | 86% / 72% | same model | gaps |
| Who is ahead, AUC (health count: 0.78) | 0.83 | 0.82 | 0.83 | slightly better |
| Winning after a two-Pokemon lead | 97% simulated | 97% simulated | 98.5% real (68 games) | strong |

- AUC is the chance that a won position is rated above a lost one; 0.5 is guessing.
- On turns 2 to 5 the value is no better than counting health (−0.016 [−0.049, 0.020]). From turn 6
  it is clearly better (+0.094 [0.055, 0.140]).
- Only 1 of 110 losses ever had a two-Pokemon lead. Losses come from the early and middle game.

## 3. The "cheat" test: unproven

300 positions, half from weak rosters, 64 finishes per choice against the opponent's real reply.

| Comparison | Gain in points |
|---|---:|
| Told the real reply, over normal search | +3.4 [2.1, 4.8] |
| Flattened realistic forecast, over normal search | −0.1 [−1.0, 0.8] |
| Normal search, over instinct | +1.5 [0.1, 2.7] |

Taken alone, +3.4 is under the 4-point bar, which says not to work on in-search prediction. But
the trust check failed: simulated 55% against real 35%, where 5 points was allowed.

| Position | Network forecast | Simulated | Real |
|---|---:|---:|---:|
| Even (128) | 48% | 60% | 33% |
| One ahead (48) | 76% | 85% | 73% |
| Two or more ahead (18) | 96% | 98% | 100% |
| One behind (68) | 22% | 37% | 13% |
| Weak rosters (150) | 33% | 46% | 19% |
| Other rosters (150) | 56% | 64% | 51% |

Weak rosters were chosen because they went badly, which inflates their gap and the overall one. The
gap remains (13 points [6, 20]) on the other rosters.

## Two evidence bugs, real but minor

1. `BattleMemory._observe_damage` updates the opponent's HP before the damage we dealt is measured,
   so that damage is never recorded.
2. `_physics_evidence_weight` treats a knockout as an exact damage value, not a lower bound.

Correcting both offline changed 1.3% of moves and removed 0.1 points of the 20-point gap. Worth
fixing, but not a cause of the losing record. The network was not retrained with corrected inputs.

## Limits

- "Practice opponents are too easy" is an inference. Wrong guesses about hidden sets could add to
  the gap; correcting stat evidence did not reduce it.
- One roster decides the failed picking check, on nine full-search games.
- The cheat arm scores on the same guessed boards it searched, which favours it slightly.

## Reproduce

```sh
export VGC_SHOWDOWN_REPO=$PWD/runs/diagnosis_v1/simulator OMP_NUM_THREADS=1
.venv/bin/python -m offline.diag_rosters
.venv/bin/python -m offline.diag_spreads
.venv/bin/python -m offline.diag_preview trust
.venv/bin/python -m offline.diag_skills
.venv/bin/python -m offline.diag_oracle
.venv/bin/python -m offline.diag_evidence
```

Outputs are in `runs/diagnosis_v1/` (not committed).
