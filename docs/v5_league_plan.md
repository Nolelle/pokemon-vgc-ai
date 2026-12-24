# Plan: one long V5 run in a more varied league

Status 2026-12-23, revised the same day after an outside review: built and tested, **not started**. Waiting for the owner. No change to the live bot,
champion or defaults.

## Why another long run

The learning curve of the 1.5M-game campaign, re-scored on held-out ladder teams (10,000 mirrored games per
row, `offline/league_check.py`, no search; same teams used in earlier tests, never in training):

| Final V5 C against its own checkpoint at | Seed 12600000 | Seed 12700000 |
|---|---:|---:|
| 100,000 games | 53.3 [51.2, 55.4] | 52.7 [51.0, 54.5] |
| 500,000 | 51.5 [49.7, 53.3] | 52.9 [51.1, 54.8] |
| 1,000,000 | 51.4 [49.7, 53.0] | 51.4 [49.5, 53.2] |

Over the whole 1.4M games the gain averages about 1 point per 500,000. It was not steady: the first seed was flat
between 500,000 and 1M, the second between 100,000 and 500,000, and neighbouring ranges overlap. Slow progress
is plausible, not proven. A 500,000-game trial scoring 50-51% cannot tell it from none, so a longer run is a fair test.

Expect small steps. At the old pace 3M games would add about 6 points at most, and curves usually flatten. The averaged
V5 C scores about 55% against the V4 champion on these teams without search. An earlier 1,000 games with a single
checkpoint on the development teams gave 50.1%.

## What differs from the old setup

| | Old (`train_v5_big`) | New (`train_v5_league`) |
|---|---|---|
| Lineups | 905, about 370 effective after weights | 2,497: the old pool (60%) and public ladder lineups (40%) |
| Sets | each team fixed | in half the teams, each Pokemon has a 1 in 3 chance of another complete set the species carries elsewhere |
| Exact teams in 20,000 draws | at most 1,048 | 11,203 |
| Opponents | itself, its start, the V4 champion, its last checkpoint | itself 40%, last checkpoint 4%, older selves and its start 12%, 11 differently trained models 32%, one human-like model 12% |
| Choice of opponent | fixed list | more games against those that beat it, squared loss rate, 10% spread evenly |
| Per batch | one opponent for 200 games | five shards of 40 games, each with its own opponent |

- Shares are of training data, measured in a 40,000-game trial. Self-play is only 25% of games, but both seats learn from it.
- The weighting works inside a group. It never changes the groups' shares, so it cannot crowd out the human-like model.
- At most six own past versions are in play, spread over the run, and the starting model keeps a quarter of that group.
- V4 training already used loss-weighted opponents (`train_rust_vec.py`); `train_v5_big.py` did not.
- 400 sampled teams: all legal in Showdown's `validate-team`. No held-out roster can enter; a test checks it.
- The 11 other models all descend from the V4 family. The human-like one (`human_v2`) differs most, and V5 C beats it
  about two games in three. `rl_w0.03` was dropped because it had lost its likeness to people, and `v4c` because it
  was trained for the previous regulation. The variety is real but not wide.
- Unchanged: PPO with a learned value baseline, 1e-5 body rate, 200 games per batch, current weights, and the
  existing extra goals of predicting move order and the opponent's reply.

Left out, with reasons:

- **Restarting from human imitation.** The human-like model wins 19 to 31% against V5 C. It is an opponent, not a start.
- **Opponents that search.** One searched decision takes about 2 seconds, which would make games hundreds of times slower.
- **Rivals trained only to beat the learner.** One such rival gave +1.4 [-0.4, 3.2]. One is in the league, another
  is kept for testing. Fresh rounds are the first thing to add if progress goes flat.
- **More perturbation of Stat Points.** Swapped sets already bring their own spreads; invented ones may be implausible.

## Size of the network

Measured speed of the whole loop, short runs:

| Network | Parameters | Games/s |
|---|---:|---:|
| Current: 256 wide, 6 layers | 6.8M | 156 |
| 384 wide, 6 layers | 14.4M | 101 |
| 512 wide, 6 layers | 24.9M | 50 |

A wider network cannot reuse V5's weights directly. It would first have to relearn what took V4 and V5 over ten
million games. Two extra layers, which could reuse them, scored 49.9% after 500,000 games. So the first run keeps
the current size. If it goes flat, a 384-wide network taught by the best V5 is the next step.

## The run

One run from V5 C with its optimizer state, seed 120000000, for 3M games, extended to 5M and then 10M while it
keeps improving. It saves every 10,000 games and resumes with the same command.

Every 500,000 games, `run_v5_league` scores the average of the last five saved checkpoints on 60 held-out ladder
teams, mirrored and without search: 20,000 games against V5 C averaged the same way, 20,000 against the same run
1.5M games earlier, and 10,000 against each of four frozen opponents outside the league (V4 champion, V5 C's other
seed, a model trained to beat us, and `human_v1`, the parent of the league's human-like model). It also reports:

- win forecasts on 1,270 own ranked and 3,000 public games (Brier error and AUC, against V5 C);
- how widely the policy spreads its choices (entropy), because search needs alternatives to look at;
- win rates by team type, for information only: snow, rain and sand have one to four teams each.

**Stop rule**, automatic:
- *Worse:* two checks in a row clearly below V5 C.
- *Flat:* from 3M games on, two checks in a row under 51% against itself 1.5M games earlier. Nothing stops for being
  flat before 3M, so slow gains have time to show.

A stop is recorded. Continuing takes `--after-stop`, and checks made before the stop then no longer count.

**Pass marks**, fixed before the run:
1. at least 52% against the averaged V5 C, with the 95% range above 50%;
2. better than V5 C against the four frozen opponents together, range above zero;
3. forecasts on real games not clearly worse: on neither set may the whole range of the Brier change (x100) lie above +0.5;
4. with search on both sides, 800 games against the averaged V5 C, low end above 46%;
5. marks 1 and 2 hold on the 48 `final` teams, scored once, at the very end. The code refuses a second scoring.

Marks 1 to 4 decide whether to extend past 3M. `final` never does. It was used once before, for the 1.5M models.

Why 52 and not 53: averaging alone gave V5 C 50.7 [49.5, 51.9] against its last checkpoint, so the baseline is now averaged
too. The range at 20,000 games is about +-1.1. A true gain of 3 points passed the old mark half the time and passes
this one 96% of the time; no gain passes under 1%. A true gain of 2 points passes half the time.

Mark 4 is a guard, not proof of a gain. The range at 800 games is about +-3.5: it catches a loss of 4 or more points
98% of the time, and a true gain of 2 points passes 92% of the time. It takes about 2.2 hours
(`offline/league_search.py`). Before any ranked use, the same match against the V4 champion, which plays on the ladder
now, must reach the same mark: another 2.2 hours.

Then measure how well a short run trained only to beat it does, compared with the same run against V5 C.
A pass earns a proposal for ranked games. It does not change the bot. Simulated gains have not yet been shown to
carry over to the ladder. One seed cannot separate a gain of a point or two from a lucky run.

## Time on the Mac

Three unattended trials ran at 100 to 156 games/s; daytime mode ran at 105 to 108. Each check takes about 6 minutes.

| Games | Unattended, with checks | Daytime mode | Disk |
|---:|---:|---:|---:|
| 3M | 6 to 9 hours | about 9 hours | 2 GB |
| 5M | 10 to 15 hours | about 14 hours | 3 GB |
| 10M | 21 to 30 hours | about 28 hours | 6 GB |

The search match at 3M adds about 2.2 hours, so allow 8 to 11 hours for the 3M decision.

The longest unbroken trial was 24,000 games, so speed over many hours is untested. 18 GB is free on the disk.

## Before starting

The code needs current `main`, and its test copy sits in a temporary folder. Put it on `main` by pull request, update
the owner's folder, renew the three readiness gates, then run:

    caffeinate -i .venv/bin/python -m selfplay.run_v5_league --seed 120000000 --games 3000000
