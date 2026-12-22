# A practice opponent that plays like people

Status 2026-12-22: check 1 passed, check 2 failed. Marks were fixed before any model was trained. No change to the bot,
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

## Results, 2026-12-22

Model `runs/human_data/human_v1.pt`: V5 C fine-tuned for three epochs at 3e-4 (dev people chose
between six settings), best epoch kept. About 30 s per epoch with the faster Metal sums and fused
AdamW of `claude/project-thread-v28f55`; the three readiness gates passed on the combined code.

Data: 20,675 saved replays plus 3,239 newer ones. 159 of 3,905 accounts were set aside. All
minimums were met: 39,073 training turns; in range 645 training people with 11,429 turns, 195 test
people with 3,013 turns and 564 switches.

### Check 1: passed

Lower surprise is better. The baseline is V5 C at its best fitted temperatures (6.7 for turns).

| Test people | V5 C, flattened | Human-like | Gain [95% range] |
|---|---:|---:|---|
| **Main: moves and switches, 1400 to 1649** | 1.690 | 1.453 | **0.237 [0.203, 0.272]** |
| All ratings | 1.692 | 1.443 | 0.250 [0.234, 0.265] |
| Guessed moves left in | 2.556 | 2.196 | 0.361 [0.323, 0.398] |
| Switch or not (Brier) | 0.078 | 0.069 | 0.009 [0.005, 0.013] |
| Target | 0.467 | 0.351 | 0.116 [0.099, 0.132] |
| Replacements | 0.665 | 0.640 | 0.025 [-0.006, 0.057] |
| Team preview | 4.048 | 3.400 | 0.648 [0.537, 0.766] |

V5 C without flattening scores 4.775 on the main measure. The gain is the same for accounts with
three or more timed replies (0.243), so unchecked accounts do not explain it. The rating tag does
nothing: a wrong tag changes surprise by 0.004 at most.

### Check 2: failed

6,000 games per arm against V5 C, held-out teams, both seats:

| | Wins | Switches | Protects | Turns per game |
|---|---|---:|---:|---:|
| **Sampling, top rating tag (the mark)** | **18.7% [17.2, 20.2]** | 9.5% | 17.6% | 8.1 |
| Sampling, other tags | 18.9% to 19.3% | 9.5 to 9.7% | 17.4 to 17.6% | 8.1 |
| Exploration: scores divided by 0.5 | 31.6% [29.3, 33.9] | 8.8% | 18.4% | 8.3 |
| Exploration: scores divided by 0.1 (nearly its top choice) | 38.9% [36.2, 41.6] | 8.4% | 18.3% | 8.3 |
| V5 C against itself | 49.5% [47.4, 51.8] | 7.4% | 11.9% | 7.7 |

Double switches (0.7% of paired turns) and game length are normal, and illegal choices are masked.
Most of the shortfall comes from sampling: the model spreads its chances over what many different
people might do, so drawing from it each turn mixes styles no single person has. The sharper rows
were run after the failure and do not count towards the mark.

### Verdict

By the rule above, keep it as a forecast of replies and a second test opponent. Do not put it in
the training league as it is.
