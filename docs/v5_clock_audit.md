# How much time the ladder actually allows

The search bot had substantial unused timer capacity in its 100-game V5 search arm. Showdown announced at least 385 seconds of bank remaining at every request and the full 55-second cap at every ordinary request. The bot typically took under three seconds. Its current 10-second move budget comes from internal guard arithmetic, and in one game that arithmetic skipped search on four decisions with 385 seconds of actual server bank still available.

## Server rules and observed timer

The stored state bundles for all three 100-game arms report the same clean local Showdown revision, `71f3f3178ae50583272f9686a29c6c3a877f3e6f`. The audit checked the matching clean checkout and recorded hashes of the three timer source files. Its `config/formats.ts` assigns `VGC Timer` to Regulation M-D; `data/rulesets.ts` defines the rule; `server/room-battle.ts` applies it.

| Setting | Seconds |
|---|---:|
| Battle-wide player bank | 420 |
| Additional initial grace | 90 |
| Team preview cap | 90 |
| Regular and forced-switch request cap | 55 |
| Bank added per turn | 0 |
| Timer tick | 5 |

The server counts down in five-second intervals while a player has a pending choice. The time-bank grace is the amount above the normal bank, and the first subsequent turn caps the bank at 420. If a connected player reaches the per-request time limit with bank remaining, the VGC rule sends the simulator a default choice. Exhausting the bank forfeits the game. The disconnection timer is separate. Waiting for an opponent after submitting a choice does not consume our clock.

Every one of the 3,181 recorded decisions across the three arms matched one actual private `Time left` server announcement following its request. The V5 search arm had 100 preview requests with 90-second caps and 964 other requests with 55-second caps. All three arms had no warnings about our own countdown, no recorded own inactivity losses and no client deadline or exception fallbacks. V5 search had one opponent inactivity loss.

## V5 search, repeated timing measurements

These times measure client decision processing recorded by the clock guard, including its preparation and cheap fallback computation. They do not measure network round-trip time or the server's full wall time from request to received choice.

| Decision | Count | Median elapsed, s | 95th percentile, s | 99th percentile, s | Longest, s |
|---|---:|---:|---:|---:|---:|
| Preview | 100 | 0.073 | 0.148 | 0.194 | 0.567 |
| Normal move | 560 | 1.786 | 3.136 | 5.785 | 7.127 |
| Critical move | 238 | 0.874 | 2.111 | 2.389 | 2.510 |
| Forced switch | 166 | 0.169 | 0.289 | 0.590 | 0.818 |
| Move request with voluntary switch | 125 | 1.706 | 2.879 | — | 5.591 |
| Move request with no voluntary switch | 673 | 1.536 | 2.868 | — | 7.127 |

Voluntary switches are mixed into the ordinary and critical moves when the chosen wire contains at least one switch. The two lower rows partition the 798 move requests. The bot had 2.87 seconds left even on the slowest ordinary decision's 10-second internal budget. The server announced 55 seconds for that decision, leaving 47.87 seconds when subtracting measured client computation alone. The latter difference excludes request processing and transmission time.

The 165 successful forced switches with a four-second guard were marked `budget_trimmed`; this is the existing search implementation deliberately adjusting its work under the cap. Zero move decisions were marked trimmed. All successful moves had a 10-second internal budget. The four guard fallbacks are included in the elapsed distributions and are separately recorded in the audit JSON.

## Battle-wide usage and extremes

| Arm, 100 games each | Decisions | Median sum of decision times per game | Maximum sum | Lowest bank announcement | Games with zero observed bank debit |
|---|---:|---:|---:|---:|---:|
| V4 search | 1,077 | 10.74 s | 38.43 s | 405 s | 99 |
| V5 policy | 1,040 | 0.51 s | 3.15 s | 420 s | 100 |
| V5 search | 1,064 | 11.63 s | 47.59 s | 385 s | 96 |

In V5 search, the median number of moves was 8, the 95th percentile 13, and the longest game 20 moves (two games). The longest games also included two forced switches and preview. Their last observed bank was still 420 seconds. Both used less than 24 seconds in total measured decision computation.

Comparing successive server bank announcements after preview, 852 V5 search intervals spent zero bank time and 12 spent five seconds, for a total of 60 seconds of observed bank debit across all 100 games. All 12 charged intervals followed normal moves. Of the 100 games, 96 showed no debit through their last announcement, one showed five seconds, two showed ten seconds each, and the worst showed 35 seconds. The final decision in each game has no following timer announcement, so the exact final remaining bank is unavailable. Preview grace may also have been used before the first ordinary turn without a subsequent record of that expense.

| V5 search extreme | Battle suffix | Outcome | Measured decision time summed | Lowest announced bank |
|---|---|---|---:|---:|
| Worst measured time and bank | 2730875734 | Win | 47.59 s | 385 s |
| Second-lowest bank | 2730876244 | Loss | 31.90 s | 410 s |
| Slowest individual move and second-longest summed time | 2730877344 | Loss | 34.78 s | 410 s |

The single slowest move was turn one of `2730877344`, 7.1265 seconds, with 420 seconds of server bank. The four slowest move decisions were all turn one. The complete ranked tables and every matched decision are available in the audit JSON.

## The four clock fallbacks were a guard boundary

In the worst game, `2730875734`, four consecutive requests from turn nine's forced switch through turn twelve had an authoritative 385 seconds of bank and 55 seconds of per-request time. The conservative client estimate rounded prior requests up to five-second increments, so it reported 380 seconds for each. In `src/vgc/clock.py`, the guard reserves 125 seconds for 25 assumed future decisions, then another five seconds as a safety margin. With a nominal 380-second estimate, it computes `(380 - 125 - 5) / 25 = 10` seconds. A small fraction of a second elapses between request arrival and calculation. When that deduction reduces the result below ten seconds, flooring to a five-second tick returns five seconds. The guard treats five seconds or less as fallback-only.

This arithmetic explains why the guard returned a zero budget for those four requests. Their actual server bank and cap were ample. The saved trace rounds the client estimate to one decimal place and does not store the subsecond internal wall time or the computed pre-floor allowance, so the tiny subtraction is inferred from the guard implementation and matching recorded values. It can be reproduced directly with `budget_seconds` just below and at 380 seconds.

The client estimate was typically five seconds lower than the actual next announcement, because it pessimistically rounds any prior computation up by one tick. In 861 of 1,064 V5 search decisions the difference was exactly five seconds, in 202 it was zero and in the remaining decision it was 5.1 seconds. This is consistent with a 5-second guard debit even for computations shorter than a server tick.

A larger search should retain an adaptive battle-wide reserve, track elapsed computation against a hard per-request deadline, and return the best fully evaluated move if deeper work cannot complete. Simply raising `clock_cap_normal_s` will not increase the existing derived 10-second limit on a full 420-second bank. The budget formula and the avoidable fallback boundary require attention. Benchmarking larger widths within measured 10-, 15- and 20-second stopping budgets is justified by the historical headroom. The 55-second per-turn maximum is a server limit, while 420 seconds for the game still means a 20-second decision cannot be assumed safe on every turn indefinitely. Twenty fully used 20-second moves would consume about 400 seconds before switches or network delay, which is a stress scenario rather than observed usage.

These saved games establish actual headroom on the tested checkpoint, configuration, machine and ladder workload. Wider/deeper search needs fresh timing measurements under its new workload. The state messages have order but do not save exact receive timestamps; server-announced banks and turn caps are direct evidence, client elapsed times are direct separate evidence, and time remaining after sending each final choice cannot be reconstructed exactly.

## Reproduce

`.venv/bin/python -m offline.v5_clock_audit` reads the existing ladder ledger, all 300 trace and replay-state pairs and the matching local Showdown timer source. It writes `runs/v5_clock_audit/summary.json` and `runs/v5_clock_audit/decisions.json`. The script verifies the three arms, IDs, timer source pin, request pairing, trace decisions and server bank monotonicity. It excludes preview and the last request from debit attribution because their actual charges are not recorded. The existing clock tests passed (16 tests). No live sessions or timer changes were made.

## Rounding fix applied after the audit

The current guard keeps fractional seconds when dividing the bank among remaining move and switch requests. It still reserves at least one server tick per decision, holds back the existing margin and respects the request cap. Preview grace and low-bank fallback remain in place. A full bank now allows 11.6 seconds for a normal move. At 379.999 seconds the guard allows 9.99996 seconds or four seconds for forced replacement. The former guard is retained in offline/v5_clock_trial.py for comparison. Replaying the 964 V5 non-preview requests with one millisecond elapsed on each rounded client estimate changes fallback-only decisions from four to zero. This verifies the budget decision, without predicting which battles would have changed outcome.
