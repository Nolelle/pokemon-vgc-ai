# V5 C ladder diagnostic review

2026-12-18, first 15 saved battles in the V4 search / V5 C policy /
V5 C search ladder probe. This is exploratory evidence from sequential sessions
with different opponents. It cannot settle which checkpoint or search setting is stronger.

Rerun from the repository root after additional battles have been saved.

```sh
.venv/bin/python -m offline.v5_ladder_analysis \
  --ladder-log runs/ladder-v5c-ab/ladder.jsonl \
  --out runs/v5_ladder_analysis/report.json
```

The JSON report contains per-game and per-turn records, results by arm and outcome, actual
opponent move and switch execution labels, recorded belief coverage, selected search
probability and value, and measured decision clocks. The analyzer checks outcome,
battle identity, aligned trace/state decisions and the equivalent execution audit
of the HTML replay and saved state-replay protocol. It reads only saved artifacts
and does no live play, training or simulated counterfactuals.

## Results

| Arm | Win–loss | Win rate, Wilson 95% interval | Median opponent rating | Move decisions | Search overrides |
|---|---:|---:|---:|---:|---:|
| A, V4 search | 4–1 | 80%, 38–96% | 1421 | 44 | 21/44 (48%) |
| B, V5 C policy | 1–4 | 20%, 4–62% | 1567 | 36 | N/A |
| C, V5 C search | 3–2 | 60%, 23–88% | 1461 | 38 | 20/38 (53%) |

There were 157 decisions including preview and forced switches. All 15 replays
agreed with the state-replay execution audit. No fallback, missing clock or
recorded budget overrun occurred. Two losses against Pory33r were against
the same visible lead and brought four, beginning with exactly the same two
decisions. The samples are small and correlated, and their opponent ratings
differ. The Wilson intervals illustrate sampling uncertainty under independent
games, an approximation here.

| Arm | Move median / 95th percentile / max (ms) | Preview median (ms) | Forced switch median (ms) |
|---|---:|---:|---:|
| A | 1182 / 2248 / 3414 | 652 | 315 |
| B | 48 / 72 / 1033 | 73 | 34 |
| C | 1461 / 2832 / 3170 | 74 | 202 |

The move clock includes the full recorded decision latency. Median V5 C
search was about 24% slower than V4 search across unmatched positions. The
largest recorded V5 C search move still took only 3.17 s, against the recorded
10 s normal move budget. Zero move decisions reported budget trimming in
either search arm.

Search overrides are the rate of selected search actions differing from
the network's greedy joint action, as recorded at the time. V4 overrode 16/34
move turns in wins and 5/10 in losses. V5 C search overrode 13/23 in wins and
7/15 in losses. These counts do not measure the effect of individual overrides,
since the omitted policy action has no observed outcome. Search selected-action
probability had medians 0.99925 and 0.99815 for A and C, respectively. These
probabilities describe the search selection distribution; the separate search
value is also a model score and does not establish a calibrated chance of winning.

## Opponent information

The recorded search traces do not include the opponent action shortlist,
predicted switch/target distribution, or each sampled world. Actual submitted
opponent targets and moves prevented by flinch or an earlier knockout often
cannot be recovered from public logs. Consequently, accuracy for submitted joint actions is unavailable. The frozen
opponent-head class reconstruction below supplies a narrower forecast check.

The analyzer checks a narrower prediction directly: whether the opponent's
subsequently executed move appeared in the belief snapshot recorded before our
decision. It uses the existing conservative replay supervision masks and checks
that slot species in the pre-decision state agree with the public replay. It
counts executed move labels with no previously known move and records whether
the estimated list or any coherent set configuration contained that move. The
highest-estimated metric measures the coverage of the most probable candidate
move in the set prior, not the most probable opponent action. Only moves observed
in execution can enter this denominator, so these numbers cannot certify complete
opponent movesets or all legal replies.

| Arm | Executed move labels | Previously unrevealed | Listed in estimated move prior | Listed in any coherent configuration | Highest estimated |
|---|---:|---:|---:|---:|---:|
| A | 58 | 37 | 36/37 | 36/37 | 17/37 |
| B | 50 | 34 | 34/34 | 34/34 | 20/34 |
| C | 54 | 33 | 31/33 | 32/33 | 15/33 |

The three estimated-list omissions were Archaludon Snarl (A, turn 4,
2730739529, win), Regidrago Dragon Pulse (C, turn 2, 2730765891, win), and
Basculegion Liquidation (C, turn 6, 2730766706, loss). Liquidation appeared
in a coherent configuration with recorded weight 0.228. Both of the others
were absent from the recorded coherent configurations at those decisions.
Neither winning example establishes a cost for the omission.

Across active opponent slot observations, there remained an average 2.44,
2.92 and 2.79 unknown move slots out of four for A, B and C. Items were unknown
in 40/70, 39/66 and 38/66 observed slots, and abilities in 29/70, 25/66 and
33/66. These repeat observations across turns; later information can reduce
uncertainty. Unrevealed move coverage was high in this small sample, yet
the identities of unrevealed items, exact stat spreads, and action selection
remained uncertain.

## Individual losses

Every session loss had the ladder runner's generic `lost_positioning`
classification (confidence 0.3). The rule's specialized note fields were
absent from these Rust traces, so it is not evidence of a particular cause.

The following cases identify observed positions and outcomes to investigate.
They do not measure the outcome of a different decision.

| Arm / battle suffix | Recorded evidence | Question for offline analysis |
|---|---|---|
| A / 2730739664 | From turns 5–7, our Salamence and Heatran repeatedly attacked the opposing last Heatran, which used Protect each turn. Before turn 8 its prior Protect counter was 3 and the search value was +0.9934. On turn 8 it used Earth Power before our Heatran's attack, critically hit and knocked it out. | Validate endgame speed, item and Protect streak probabilities on legitimately sampled public worlds. |
| B / 2730763652 | Froslass and Venusaur fainted on turn 1. Pelipper survived the double target on turn 3 and used Tailwind. Charizard subsequently knocked out Rillaboom on turn 5. | Compare opening and speed-control responses across plausible weather configurations. |
| B / 2730764335 and 2730764894 | Identical T1 Moonblast/Gunk Shot pairing against Whimsicott/Floette. Tailwind and Floette Moonblast knocked out Sneasler before it could attack. Both games reached a T4 double Protect and T5 Shadow Ball into Basculegion Protect, losing Froslass. | Test the opening against known speed-control replies; examine policy ranking when an attacker can be knocked out before acting. |
| B / 2730764753 | On turn 1 Politoed's Ice Beam knocked out Salamence before its chosen Hyper Voice. On turn 4 Heatran flinched and the switched-in Rillaboom was knocked out. | Check weather, lead and switching vulnerability. |
| C / 2730765348 | On turn 2 both opposing leads fainted for one of ours. T3–4 targeted Basculegion into Protect. T4 search value was +0.348 and T5 +0.534; both of our active Pokémon fainted on T5, after priority Aqua Jet and Venusaur Earth Power. Search overrode the policy on T1–5. | Audit double targeting, Protect and priority coverage at T3–5, including world variation and reply ranking. |
| C / 2730766706 | T1 opponent Sneasler flinched ours, then Floette knocked ours out. T4 Rillaboom fainted to two opposing attacks. Search agreed with policy on T1 and T2 and overrode it on T3 and T4. T6 opposing Basculegion Liquidation was absent from the estimated move list. | Audit preview choice and speed/priority-sensitive opening, then reply coverage and set sampling in the endgame. |

A reproducible next test would reconstruct the pre-decision public states for these
cases and matched wins, holding player-visible information and the model fixed.
Save opponent reply distribution, coverage in sampled worlds and policy/search
action ranks, and compare to the masked execution labels. Judge the candidate
changes against independent offline positions and longer matched ladder samples.

## Frozen opponent-head replay

The V5 C checkpoint also has a trained opponent head that forecasts three
classes per opposing slot: move, switch and pass. Although the ladder did
not log its predictions, the frozen model can reproduce them from the
same player-visible protocol feed and history encoding used by the live
network. This is a reconstruction of the policy head, independent of the
search's unlogged per-world reply selection.

```sh
.venv/bin/python -m offline.v5_ladder_forecasts \
  --ladder-log runs/ladder-v5c-ab/ladder.jsonl \
  --out runs/v5_ladder_analysis/forecasts.json
```

The script checks the saved checkpoint hash and the history-presence flag
against the actual trace. It feeds the channel one protocol line at a time
through the recorded observation cutoff, computes softmax probabilities
from the frozen opponent head, and only then joins the hindsight labels.
A check replacing all future messages after the first regular decision
produced exactly the same observation hash and probabilities.

The training label order is verified against
`selfplay/v53_rollout.py::opponent_targets` and
`src/vgc/rl/v53.py::opponent_logits`. Regular turns only are scored.
Each observed move or voluntary early switch must pass the conservative
replay supervision mask. Pass labels are allowed only for empty active slots
with no required action. Unobserved, ambiguous, prevented or involuntary
actions are masked. A predicted pass in an occupied slot counts as an
error. These are partial execution-class labels, and the accuracy could differ
for unseen submitted orders.

Across the 10 initial V5 C games, 74 regular decisions supplied 148 opposing
slot forecasts. There were 129 scorable slot labels and 19 ambiguous labels.

| Scored subset | Model correct | Move-if-present, pass-if-empty baseline | Switch recall |
|---|---:|---:|---:|
| All slots (129) | 123/129 (95.3%) | 120/129 (93.0%) | 4/9 |
| Occupied slots (113) | 107/113 (94.7%) | 104/113 (92.0%) | 4/9 |
| B, policy (63) | 60/63 (95.2%) | 56/63 (88.9%) | 4/7 |
| C, search (66) | 63/66 (95.5%) | 64/66 (97.0%) | 0/2 |

The model correctly identified 103 of 104 observed moves, 4 of 9
observed switches and all 16 empty-slot passes. Move is by far the most
common observed class. The model gained three correctly classified slots
over the simple baseline, with only nine switches available for evaluation.

For probabilistic comparison, a separate baseline uses Laplace-smoothed
class frequencies conditional on slot presence, estimated from the other
battles in each scored subset. Across occupied slots the model's mean
negative log likelihood was 0.199 versus 0.301 for this frequency baseline;
its multiclass Brier loss was 0.094 versus 0.151 (lower is better for
both). Probabilities appear informative on these selectively observable
labels, but the sample is too small to establish robust switch prediction
and both switch accuracy and overall scores may change on later games.
The policy head predicts only the three action classes, so these results
do not establish opponent move identity, target, joint response, or search-world
reply accuracy.
