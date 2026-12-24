# How much of V5's early forecast error could be fixed?

Status 2026-12-23: finished. About a third of the error is fixable at least; middle tier. Measurement
only: no training, no ranked games.

**What is already known**
- Replaying 768 saved positions on turns 2 to 5 gave V5 C an error of about 21 points against the
  true chance of winning ([audit](v5_value_audit.md)). That used our own team against 48 teams, and
  did not say where the error comes from.
- "No better than counting health on turns 2 to 5" came from 266 ranked games. On 7,719 public games
  V5 was clearly better (AUC 0.771 against 0.718; [follow-up](diagnosis_v1.md)). The larger sample
  is the better guide.
- A small correction to the frozen forecast lowered its error but did not improve search.

**Question.** A player cannot see the opponent's sets, stats or unrevealed Pokemon, so no forecast can
match the true chance exactly. How much of V5's error comes from that, and how much could a better
forecast remove?

**Method.** `offline/forecast_check.py`, V5 C on both sides, choices sampled.

1. Play 1,000 games between the 59 held-out ladder teams and stop each at a random turn from 1 to 5.
2. *Truth:* finish the real position 96 times.
3. *Public playouts:* build up to 10 full boards from what the player can see, as the live bot does,
   and finish 96 games across them, using no hidden detail.
4. Compare V5's forecast, the public playouts, and a blend of the two with the truth. The blend is
   fitted on other positions (10 folds). Errors use two independent halves of the finishes, so the
   luck of the finishes cancels.

The blend's error is a ceiling on what hidden information costs, because a better public forecast may
exist. So the fixable share, (V5 error - best error) / V5 error, is a floor.

| Fixable share, fixed before running | Reading |
|---|---|
| At least 50%, 95% range above 25% | worth a training trial that teaches the forecast from many finishes |
| 25% to 50%, or 50% with a wider range | partly fixable; weigh against other ideas |
| Under 25% | this method finds little to fix; stop working on the forecast |

Ranges resample both teams. Errors are quoted as squared error and as its square root in points.

**Limits.** The truth here means V5 C playing itself, not people. A more accurate forecast has not
yet led to better moves in any earlier test.

## Results, 2026-12-23

1,000 positions, no failures. The same check was then repeated on the 48 development teams built from
recorded team sheets. That was not in the plan: the ladder teams have gaps filled from the same public
statistics that the guessed boards use, which could have flattered the public playouts.

| Error against the true chance (points; squared error) | Ladder teams | Team sheets |
|---|---:|---:|
| Always the average | 33.8 | 36.8 |
| V5 C | 22.6 (0.051) | 23.2 (0.054) |
| V5 C, recalibrated by turn | 22.6 | 23.3 |
| Public playouts alone | 21.3 (0.045) | 21.7 (0.047) |
| Blend of the two | 18.4 (0.034) | 19.5 (0.038) |
| **Fixable share, at least** | **33% [20, 43]** | **29% [17, 39]** |

**Verdict:** the middle tier, partly fixable. The rest is hidden information or needs a better method;
this check cannot separate those. Recalibration does nothing, so V5 misjudges particular positions
rather than being over- or under-confident overall.

**The guessed boards are too easy.** Playouts on them score above playouts of the real position:

| Turn | Ladder teams | Team sheets |
|---|---:|---:|
| 1 | +9.7 [4.0, 15.4] | +8.3 [1.9, 14.4] |
| 2 | +11.4 [6.7, 16.4] | +10.1 [4.4, 15.8] |
| 3 | +6.4 [1.2, 11.5] | +3.2 [-1.4, 8.1] |
| 4 | +3.8 [-0.3, 8.1] | +4.5 [-0.2, 9.2] |
| 5 | +1.2 [-3.6, 6.0] | -0.2 [-4.0, 4.0] |
| All | +6.5 [4.0, 8.9] | +5.2 [2.6, 7.8] |

V5's own forecast shows no such lean (+0.9 and -0.9, both ranges include zero). The live search plans on
these boards. The lean shrinks as the opponent is revealed, which points at the guesses, but the cause
was not isolated. It was not one of the planned questions.

**For the next step.** Two earlier results argue against going straight to a training trial: picking
moves by public playouts did not beat normal search ([-0.4 points](v5_public_mc.md)), and a better
forecast did not improve search. Both used boards from the same guessing method, so finding out why
those boards are too easy comes first.

Rows and reports are in `runs/forecast_check/` (not committed).

## Follow-up: which guess makes the boards too easy?

Status 2026-12-23: main test finished; split of items and abilities below. Measurement only.

`offline/board_check.py` replays the same 1,000 positions. It rebuilds the guessed boards with the
opponent's real details swapped in one kind at a time: stats (Stat Points and nature), moves, items
(with abilities), and the four brought. It also swaps in all but one kind, and all four. Each version
gets 96 finishes. This is scoring only; the bot never sees the real details.

"Too easy" is the average of (chance on the boards - true chance). All ranges resample both teams.

| Result, fixed before running | Reading |
|---|---|
| Swapping one kind in removes at least half the lean, and leaving only that kind guessed brings lean back, both ranges above zero | that guess is the main cause |
| One of the two holds, or it removes less than half with a range above zero | that guess contributes |
| All four real, still more than 2 points too easy with a range above zero | part of the lean comes from how boards are rebuilt, not from the guesses |
| None of these | cause not found |

With four kinds tested, one false alarm is plausible, so a cause must also show on the team-sheet
teams. Turns 1 and 2, where the lean is largest, are reported separately.

### Results: items and the brought four

| Points too easy | Ladder teams | Team sheets |
|---|---:|---:|
| Guessed boards | +6.5 [4.0, 8.9] | +5.2 [2.6, 7.8] |
| Real stats | +6.5 | +5.3 |
| Real moves | +7.3 | +6.8 |
| Real items and abilities | +3.4 | +3.9 |
| Real brought four | +4.2 | +2.6 |
| All real | +0.5 [-0.6, 1.6] | +0.4 [-1.0, 1.7] |
| All real except items and abilities | +4.8 | +3.7 |
| All real except the brought four | +4.1 | +3.2 |

- **Items with abilities** and **the brought four** both contribute. On ladder teams each passes both
  halves of the test except the "at least half" size. Team sheets agree, although the removal from
  items alone is unclear there (1.3 [-0.1, 2.6]).
- Guessed stats and moves add no lean. With everything real the lean is gone, so boards are rebuilt
  correctly and the guesses are the problem.

### Split: held items or abilities?

Looking inside the guesses, the ability is right for only 58% of the opponent's Pokemon. The live code
(`live_mirror._opponent_sets`) uses set beliefs for the two active Pokemon. For the others it takes the
**first ability listed for the species**, not the usual one. Incineroar gets Blaze although public games
show Intimidate 2,824 times to 29; Pelipper gets Keen Eye instead of Drizzle; Sneasler gets Pressure
instead of Unburden.

`offline/board_check.py --split` separates the two and tries a public-only replacement: the ability seen
most in public games. Fixed before running, on both team sets:

- Abilities are the cause within this group if leaving only them guessed brings lean back, range above
  zero, and held items bring back less.
- The replacement works if, with the rest real, it leaves less than half the lean that the current
  ability guess leaves.

### Results: abilities

2,000 positions, no failures. Both marks pass on both team sets.

| Points | Ladder teams | Team sheets |
|---|---:|---:|
| Lean brought back by guessed abilities alone | 3.0 [1.9, 4.3] | 1.9 [0.9, 2.9] |
| Lean brought back by the usual ability instead | 0.1 [-0.2, 0.5] | 0.3 [-0.3, 0.9] |
| Lean brought back by guessed held items alone | 1.5 [0.2, 2.9] | 1.5 [0.2, 2.7] |
| Removed today by the usual ability alone, all turns | 1.9 [1.3, 2.7] | 1.4 [0.8, 2.0] |
| Removed today by the usual ability alone, turns 1-2 | 3.1 [1.9, 4.5] | 2.5 [1.5, 3.7] |

In public games the first listed ability is right 42% of the time (weighted by how often each species
appears) and the usual one 87%.

**Verdict:** the ability guess is a real bug in the live code, with a fix that needs only public
information. It accounts for roughly a quarter to a third of the lean. Most of the rest comes from the
brought four, which is guessed from how popular each species is, and from held items.

**Limits.** The opponent here is V5 C, and its choice of four may differ from people's, so the size of
the brought-four part may not carry over to the ladder. The ability error does not depend on that. Wins
were not measured: more accurate boards may or may not change the moves chosen.

## Does fixing the ability guess lead to better choices?

Status 2026-12-23: done. Middle row: no measured gain and no real harm, so the case for the fix is
correctness, not strength. Marks were fixed after a 60-position timing trial, before the full run. The fix is a
local commit on top of main (`runs/forecast_check/ability_fix/`), not pushed and not in the live bot.

At each position the live-style search (10 boards, 8 actions, 4 draws) runs twice from the same seed,
with the old ability guess and with the usual ability. If the choices differ, each is played out 256
times from the real position with paired luck. If they agree, the gain is zero. This detects far
smaller effects than playing whole games: at the measured speed, an hour of whole games would leave a
range of about 4 points either way.

2,000 positions on the 59 held-out ladder teams and 2,000 on the 48 team-sheet teams, turns 1 to 5, new
seeds. The two sets are averaged with equal weight; ranges resample teams.

| Gain per decision, fixed before running | Reading |
|---|---|
| Range above zero | the fix improves choices |
| Range includes zero, low end above -0.5 points | no measured gain or real harm; ship it on correctness alone, claiming no strength |
| Low end at or below -0.5 points | cannot rule out harm; do not recommend it yet |

The fixed opponent is V5 C without search, so this measures better choices against V5, not ladder wins.

### Result

All 4,000 positions finished, with no failures. The choice changed in 13.0% of ladder positions and 10.8% of
team-sheet positions.

| Gain per decision, points of winning chance | Ladder teams | Team-sheet teams | Both, equal weight |
|---|---|---|---|
| All | +0.31 [-0.24, 0.84] | +0.03 [-0.48, 0.51] | **+0.17 [-0.20, 0.54]** |
| Turns 1-2 | +0.54 [-0.50, 1.58] | +0.12 [-0.84, 1.09] | +0.33 [-0.36, 1.04] |
| Turns 3-5 | +0.15 [-0.45, 0.77] | -0.03 [-0.54, 0.39] | +0.06 [-0.31, 0.45] |

The guess is right far more often and the boards are less lopsided, but at most a small part of that reaches the
choice: a board that is too easy flatters most of our moves alike, so their order rarely changes. The remaining
error in the guessed boards should be expected to matter less for choices than its size suggests.

## What is the most a better guess of the opponent could be worth?

Status 2026-12-23: done. Drop the brought-four guess; knowing everything passes the mark. Marks were fixed after a 60-position timing trial, before the full run.

Before building a better guess of the four an opponent brought, measure the ceiling. The search runs three
times from the same seed, on code that includes the ability fix: on today's guesses, told the real four, and told
every hidden detail (four, moves, items, abilities, stats). This is offline scoring; no real bot can know these.
Choices that differ are each played out 256 times from the real position with paired luck. As before: 2,000
positions on the 59 held-out ladder teams and 2,000 on the 48 team-sheet teams, turns 1 to 5, new seeds, the two
sets averaged with equal weight, ranges resampling teams. `offline/four_check.py`.

The main question is the gain per decision from knowing the real four:

| Fixed before running | Reading |
|---|---|
| Low end above zero and gain at least 1 point | worth trying to build a better guess of the four |
| High end below 1 point | drop it: even a perfect guess adds little, and a real one would add less |
| Anything else | unclear; do not build it on this evidence |

Knowing everything is read the same way, for better guessing of any kind. If that is also dropped, stop working on
the guessed boards. A game has several decisions, so 1 point per decision is worth more than 1 point per game.

**Limits.** The opponent and the finishes are V5 C without search, and it picks its four its own way, so this says
how much the search uses the knowledge, not how well people's choices can be predicted.

### Result: ceiling

All 4,000 positions finished, with no failures.

| Gain per decision, points of winning chance | Ladder teams | Team-sheet teams | Both, equal weight |
|---|---|---|---|
| Told the real four | +0.22 [-0.43, 0.87] | +0.12 [-0.49, 0.69] | **+0.17 [-0.25, 0.62]** |
| Told the real four, turns 1-2 | +0.51 [-0.81, 1.83] | +0.41 [-0.77, 1.65] | +0.46 [-0.44, 1.36] |
| Told everything | +1.42 [0.46, 2.40] | +1.68 [0.79, 2.62] | **+1.55 [0.91, 2.22]** |

- **The four: drop it.** The high end is below 1 point. The choice changed in about 20% of positions, but the
  changes were not measurably better. Turns 1-2 alone do not rule out 1 point.
- **Everything: passes the mark.** The choice changed in about 37%. Beyond the four, the rest (moves, items,
  abilities, stats) adds 1.38 [0.80, 1.98]. This run does not say which of them matters.

The 1.55 points is a ceiling with perfect knowledge. A guess from public information can only recover part of it,
and that part is not known. Lean and choices also differ: the four causes much of the lean but little of the loss.

## Which hidden detail is worth guessing better?

Marks fixed 2026-12-23 after a 60-position trial, before the full run. Results are below.

`offline/parts_check.py` takes the same 4,000 positions as the ceiling test and tells the search one real detail
at a time: moves, held items, abilities or stats. Each choice is compared with the recorded choice on today's
guesses, from the same seed, with 256 paired finishes. The trial recomputed all 60 recorded choices and they repeated.

**Stats can only be judged on the team-sheet teams.** The ladder teams' stats were never public, so they were filled
from the same usage data the bot guesses from: 336 of 360 opposing Pokemon there already have the guessed stats,
against 109 of 360 on the team sheets. This also means the ladder half of the earlier tests understates what guessed
stats cost. Even on the sheets the stats are partly filled in, so a small stats result is not proof that they do not
matter.

| Gain per decision (moves, items, abilities: both sets, equal weight; stats: team sheets) | Reading |
|---|---|
| Gain at least 1 point and the 98.75% range (four tests) above zero | worth trying to guess better |
| High end of the 95% range below 1 point | drop it |
| Anything else | unclear; do not build it on this evidence |

The parts need not add up to the 1.55-point total, because knowing two details together can be worth more or less
than knowing each alone. The total was measured on these same positions, so the parts share its luck.

### Results: one detail at a time

Status 2026-12-23: finished. 4,000 positions, 0 failures. No single detail reaches the 1-point mark.

| What the search is told | Choices changed (ladder / sheets) | Gain per decision, both sets | 95% range | 98.75% range | Reading |
|---|---|---|---|---|---|
| Moves | 21.7% / 21.8% | +0.56 | 0.05 to 1.09 | -0.09 to 1.27 | unclear |
| Stats (team sheets only) | 20.2% | +0.33 | -0.38 to 1.04 | -0.60 to 1.26 | unclear |
| Held items | 13.9% / 19.2% | +0.05 | -0.38 to 0.46 | -0.52 to 0.58 | drop |
| Abilities | 1.0% / 4.1% | -0.11 | -0.31 to 0.07 | -0.39 to 0.14 | drop |
| Everything (earlier test) | | +1.55 | 0.89 to 2.23 | 0.72 to 2.45 | |

- Knowing everything beats knowing only the moves by 0.99 points (95% range 0.37 to 1.60). The four parts add up to
  0.73 points less than everything, but that gap could be chance (-0.20 to 1.66).
- Moves have the largest measured gain, but are not clearly ahead of stats or items (+0.23, -0.34 to 0.84, and
  +0.51, -0.06 to 1.11). These paired comparisons were added after the run.
- These are ceilings for perfect knowledge. A guess from public information recovers only part of them.
- Abilities were already nearly always right on these teams, so this does not price a wrong ability.
- The opponent and the finishes are V5 C without search, so this does not measure ladder wins.

By the marks set above, none of these guesses is worth building on this evidence.

## Would better judgement of who is winning lead to better choices?

Stopped 2026-12-23 after a 48-position trial, when the owner moved the work to training. No conclusion.
`offline/judge_check.py` scores the search's imagined positions with finished games instead of V5's forecast.
