# Why does the bot lose ranked games? Diagnosis, 21 December 2026

> **Corrected 22 December.** The first version said practice opponents were much easier than real
> ones, from a 20-point gap between simulated (55%) and real (35%) results. Half of those 300
> positions came from rosters selected because the bot lost to them. Reweighted to the real mix of
> games the gap is about 10 points [1.5, 18]. Sections 1 to 3 below stand as measured; the
> follow-up tests change the conclusion.

**Best-supported explanation: a set of opposing teams beats the bot, and it almost never practises
those matchups.** Whether practising them helps is being tested in short trials. No ranked games or
bot changes were made. Intervals are approximate 95%.

## Follow-up tests

| Question | Result | Reading |
|---|---|---|
| Are hidden details guessed wrong? | Boards rebuilt with hindsight remove 3.0 points [1.0, 5.1] of the 20 | minor (bar: 10 for a main cause) |
| Is the value wrong early? | On 7,719 public games, turns 2-5: AUC 0.771, health count 0.718, difference 0.053 [0.045, 0.060]; well calibrated from turn 2 | sound (bar: 0.03) |
| Would human outcomes teach it more? | Refit on other players' games: +0.003 AUC [0.000, 0.005] | no (bar: 0.02) |
| Is the bot predictable? | Rematches: +2.4 points per doubling of meetings, shuffle p = 0.07 | no sign |
| Are the matchups simply bad? | Players sharing 5+ of our six win 51% [36, 64] (128 games, 46 players) against near-copies; the bot wins 25% (142 games) of later games against rosters labelled hard on earlier ones, 45% expected from ratings | probably recoverable |

- Turn-1 forecasts are overconfident: the fitted slope is 0.38 on public games (1 is calibrated).
- Judged against typical players in equal positions the bot loses no clear ground on any turn
  (whole game -4 points [-9, +2]).
- 95% of the worst roster's games are one account, which has no public games, so that player's
  skill cannot be separated from the matchup.
- The V5 pool seats our exact six in 0.9% of draws and near-copies of hard rosters in 0.5%.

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

**Fixed 2026-12-22 on this branch, not merged.**

- Damage we deal is now recorded: 1,070 hits over 320 saved ranked positions, against none before.
  It stays unused, because `use_defensive_damage_evidence` is off by default. The October A/B that
  parked that setting ran while no such damage was recorded, so it did not test it.
- A hit that leaves its target on 0 or 1 HP is now a lower bound. This covers knockouts, Focus
  Sash, Sturdy and Endure.
- Found while fixing: our recoil, chip damage and healing within a turn were added to the
  opponent's next hit. Our HP is now followed through them.

On those 320 positions, old code against new with equal seeds:

| | Changed |
|---|---:|
| Input V5 reads from the live battle | 0 |
| Any guess about hidden sets, including items | 42 |
| Guessed stat spreads | 33 |
| Weights of the boards search imagines | 16 |
| Move chosen by search | 4 (1.3%) |

V5's training games are encoded from the public battle log and never use these guesses, so V5 was
not trained on the faulty readings. Search-taught models, including the V4 champion, had teachers
that did use them. Whether play improves was not measured; at 1.3% of moves it would take a very
large trial.

Saved ranked games keep a fingerprint of the old guesses. The checked replay tools reject the
42 positions whose guesses changed, so use an earlier commit to repeat old studies.

## Limits

- The remaining gap of about 10 points could still include easier opponents. Wrong guesses about hidden sets add to
  it slightly; correcting stat evidence did not reduce it.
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
