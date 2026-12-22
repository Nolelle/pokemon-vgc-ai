# A practice opponent that plays like people

Status 2026-12-22: marks fixed below before any model was trained. No change to the bot,
champion or defaults, and no ranked games.

## Question

V5 trains only against versions of itself. Can a copy of V5 C, taught from people's public games,
predict new people better than V5 does, and still play well enough to practise against?

## Who may teach

`offline/human_accounts.py` sets an account aside when any of these holds:

| Reason | Rule |
|---|---|
| Ours | our ranked account |
| Name | contains "bot" |
| Volume | 200 or more saved games |
| Instant replies | 70% of its solo replacements within 3 s (8+ timed), or all of them (3 to 7 timed) |
| Never sleeps | more than 24 h of play without a 5-hour break |
| Never forfeits | 30 or more games and no forfeit |

A solo replacement is the choice after a knock-out when only one side must answer, so the log's
time stamps belong to one player. Accounts with fewer than three such waits cannot be checked this
way. They bring few games each, but some programs may remain among them.

At most 20 seats per account. Accounts are split 70/10/20 into train, dev and test. A training seat
never faces a held-out person. Each seat carries its own player's rating before the game, in four
bands: under 1300, 1300 to 1399, 1400 to 1549, 1550 and above.

## Labels

`offline/human_labels.py` rebuilds the seat's view and marks every legal joint choice that agrees
with the log. Unknown parts stay open and are summed over. Forced, called and Encored moves are
unknown. A target counts only when nothing could have redirected it.

Known limits: a player's unseen moves, items and stats are guesses. A guessed move is by definition
never chosen, so a model could gain by spotting guesses. The main measure therefore removes guessed
moves from both models' options.

## Enough data (fixed before training, after seeing the first count)

V5's opponents averaged about 1470, so the range that matters is 1400 to 1649.

| | Minimum |
|---|---:|
| All training turns | 35,000 |
| Training people / turns in range | 500 / 10,000 |
| Test people / turns / switches in range | 150 / 2,000 / 400 |

## Check 1: prediction (test people, scored once)

Baseline: V5 C on the same inputs, sharpened or flattened by one temperature per task fitted on
training people.

**Main mark.** Average surprise (negative log-likelihood) of the joint choice per turn, moves and
switches without targets, among moves the player was seen to have, for people rated 1400 to 1649.
The gain over the baseline must have a 95% range above zero, resampling people.

**Guards.** None may be worse than the baseline with its whole 95% range below zero:
the same measure over all ratings; the measure with guessed moves left in; switch or not
(Brier score for the left slot); target given the move; replacements; team preview.

## Check 2: strength

The model plays V5 C on the 59 held-out ladder teams of `trial_general`, both seats, 6,000 games,
sampling its choices, tagged with the top rating band. It must win at least 40%.

Prediction failing ends the idea. Prediction passing with strength failing keeps the model as a
forecast of replies and a test opponent, after looking at double switches, double Protects, game
length and illegal choices.
