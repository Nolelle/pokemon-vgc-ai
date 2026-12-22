# Ladder losses, rechecked from first principles (22 December 2026)

**Goal:** a bot that plays any reasonable team well against opponents it has never met. Nothing may
be tuned to one team, one opponent or one test, our own ranked team included.

**Outcome:** overall, V5 C wins as often as its rating predicts. It does worse than predicted against
bots and very active accounts and better against everyone else (see the correction below). The aim is more general skill. Own-team practice did not provide it, so stage 1 in
[v5_big_run_plan.md](v5_big_run_plan.md) is withdrawn. Brackets are approximate 95% ranges.

## Beliefs checked

| Belief | Status | How it was checked |
|---|---|---|
| The bot loses more than it should | false overall, likely against frequent accounts | 1,260 rated games: won 50.0%, ratings predict 49.3%. Actual and expected agree in most opponent rating bands |
| Fifteen bad matchups cause the losses | weakened | They were chosen because they were lost. Among 30 rosters met 10+ times, 14 fall under 35%. Luck alone gives 5.5 [2, 9]; luck plus the swings of busy public accounts gives 8.3 [4, 13] |
| Its matchups are more uneven than people's | unproven | Spread (SD) about 20 points against 15 for 59 busy team-and-account pairs, from 30 accounts of which 9 are bot-named; variance .042 [.022, .062] against .023 [.018, .029] |
| Particular players beat it, whatever they bring | no sign | Same account, different roster: residual covariance -.006 [-.016, .004] |
| A rating reading measures the model | false | One checkpoint, with varied search settings, ranged from 1222 to 1678 in four days |
| Our ranked team holds it back | unlikely, simulated | V5 C wins 59.8% with it and 50.3% with 59 other ladder teams, against the same two opponents |
| Own-team practice improved the model | false in general | See below |
| Our practice opponents resemble people | false | All are copies or relatives of our model. Simulated finishes run about 10 points [1.5, 18] easier than real ones ([diagnosis](diagnosis_v1.md)) |
| A gain in simulation is a gain in rating | unproven | No simulated gain has been confirmed on the ladder |

All 1,270 V5 ranked games used one team against 142 accounts, and ten accounts supplied 58% of them.
So the ranked record says little about general skill.

## Correction: who the opponents are

Added after a recount of the 20,675 saved public games (2 to 14 December). "Frequent" means 200 or
more saved public games, or "bot" in the name. Other bots cannot be detected from names.

| V5 ranked games against | Games | Won | Ratings predict | Difference | Average opponent |
|---|---:|---:|---:|---:|---:|
| Frequent or bot-named accounts (20) | 550 | 42.7% | 48.1% | -5.4 [-9.0, -0.6] | 1472 |
| Everyone else (119) | 710 | 55.6% | 50.2% | +5.4 [0.4, 10.4] | 1474 |

- 194 of the 264 games against the "hard" rosters were against frequent accounts.
- Those accounts do not beat their ratings against ordinary public players (-0.7 [-4.2, 5.6]), so
  this looks specific to our bot. It is a post-hoc split with few accounts, and the cause is unknown.

Public games left after removing or capping these accounts, as games / distinct accounts:

| Lower rating at least | All | Both players ordinary | At most 20 games each, no bot names | One ordinary player's moves |
|---|---:|---:|---:|---:|
| Any | 20,675 / 3,671 | 5,297 / 3,235 | 4,164 / 2,945 | 15,777 / 3,621 |
| 1500 | 3,200 / 284 | 424 / 226 | 434 / 228 | 2,229 / 315 |
| 1600 | 1,425 / 63 | 26 / 30 | 83 / 43 | 850 / 94 |

The last column counts player seats, whoever the opponent was, with the rating bar on that player.

## The generality test

`offline/trial_general.py`: 59 held-out ladder teams in both seats, our team and near-copies of it
excluded, 12,000 games per model (6,000 against each of V5 C and the V4-style model), same teams and
engine seeds. The marks were fixed in the script before running.

| Average of two 100,000-game runs | With our team ([earlier test](v5_big_run_plan.md)) | With other teams |
|---|---:|---:|
| Own-team practice over V5 C | +3.5 [1.3, 5.9] | +1.3 [0.0, 2.5] |
| Varied-team practice over V5 C | -0.1 [-1.4, 1.3] | +1.5 [0.1, 2.8] |
| Own-team over varied-team practice | about +3.6 | **-0.2 [-1.5, 1.1]** |

Own-team practice bought an edge with our team and none elsewhere. It did no harm elsewhere either.
Averaging two varied-team runs may add a little general skill, roughly 10 rating points in
simulation. The 59 teams have been used in earlier tests, though never for training.

With the same model on both sides, the 59 teams win between 29% and 67%. After removing luck the
spread is about 7 points (SD), larger than any training gain measured so far.

## Options

| Option | For | Against |
|---|---|---|
| Longer varied-team self-play | Ready to run | 500,000 more games already scored 50-51% against the starting model |
| Average several varied-team runs | General, cheap, +1.5 measured | Small, borderline |
| **Practise against opponents that play like people** | Targets the one difference from the ladder that is checked and has not been addressed | Must be built. Replays hide some choices and full teams |

## Pick, and the test before committing

Human-like opponents, learned from the saved public replays. Use ordinary players' own moves (15,777
seats, 3,621 accounts) with a cap per account, not all 20,675 games, or it would mostly copy a few bots.
Earlier work flattened V5's reply forecast during search, which gained nothing. Practising against
such opponents has not been tried.

The pick rests on one belief: we can build an opponent that plays more like people than V5 does and
is still strong enough to teach. Test that before any training. Split the replays by player:

1. On players it never saw, the copy must predict moves clearly better than both V5 and a flattened
   V5, with the 95% range of the improvement above zero.
2. It must win at least 40% against V5 C on held-out teams.

If either fails, drop the idea. If both pass, run a short trial: varied teams in both seats, the new
opponents in a quarter of games, against a control without them, two seeds each. Continue only with
a gain of 2+ points and a range above zero in the generality test, against a human-like opponent
fitted on different players, and no loss against the usual opponents.

No long run until a short trial passes. A ranked trial needs its own approval, and should use
several teams.
