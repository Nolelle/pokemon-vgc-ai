# Matched complete-game V5 C search test

## Decision

The next experiment compares the confirmed unfiltered selective blend with the original search in complete games. Both use the original six-layer V5 C checkpoint trained on 1.5 million games. The blend qualifies for a larger experiment only if its win-point score exceeds 50% and the lower end of the approximate 95% paired interval grouped by opposing roster also exceeds 50%. The primary panel is 96 pairs (192 games) with a fixed seed. Any further panel would be a separate replication.

## Setup

- The fixed ladder team faces each of the 48 expanded development rosters in two separately seeded pairs. The pair uses the same teams in the same simulator seats and the same simulator seed in both games. The selective arm plays the ladder team in the first game and the opposing team in the second. That gives each method one game with each team under matched randomness. The final evaluation roster pool remains reserved.
- Both arms use the frozen six-layer V5 C checkpoint and its ordinary no-search, highest-probability team preview. Preview must match across the pair. Each seat has fixed random seeds for world sampling and the root mixture selector at each request index. Divergent play can lead to different subsequent positions and forced-switch requests.
- The original arm uses the standard 10 hidden-information worlds, eight candidate actions, four future random draws, 2,000 regret-matching solver iterations and two-turn lookahead. The selective arm uses the same budget with `selective_blend=True`. The optional extension is restricted by the real decision deadline.
- Each arm sees its own parsed `PublicGame` view and public history. The search uses its own packed team, personal battle memory and public reconstruction. The actual engine is used to play the chosen actions, check own-seat legality and verify outcomes. Forced replacement requests and single legal choices use the same cheap legal policy for both arms. For a deadline fallback both arms use the legal highest-probability raw neural policy.

The virtual local timer starts with the 420-second bank and 90-second preview grace. It applies the production clock guard to each seat's simulated remaining budget, charges measured decision wall time rounded up to five-second ticks, and removes unused preview grace before turn one. Waiting for the opposing arm, engine advancement and timed-out worker cleanup are excluded from that seat's thinking time. A timed-out result is discarded and the guard cancellation flag is set before the game is advanced. Low-bank fallback decisions and any bank depletion are recorded. The local engine does not implement server timer expiry rules. This is a conservative offline approximation of the live timer, not a real server timing measurement. CPU inference and concurrent workers can alter deadline behavior.

## Running and verification

Use the repository virtual environment. For the primary run use seed `20261220`. Run the workers in separate processes, with shard numbers 0 through 3.

```bash
.venv/bin/python -m offline.v5_full_game --out runs/v5_full_game --pairs 96 --seed 20261220 --shards 4 --shard 0
```

Workers commit one pair file only after both games complete. Repeating the command resumes the same plan by skipping already completed pairs. The plan freezes checkpoint, team, pool, relevant source files, search budget, clock parameters, runtime package versions and the complete schedule. If inputs change, use a fresh output directory.

When all shards finish, independently replay every recorded game and produce the score summary.

```bash
.venv/bin/python -m offline.v5_full_game --out runs/v5_full_game --pairs 96 --seed 20261220 --verify
```

Verification checks the frozen plan, exact matched previews, arm assignments, per-seat random seeds, every submitted action, pre-decision observation and public-history hashes, legal request hashes, semantic search action mapping, root mixture selection, reconstructed clock accounting, terminal public logs and winners. It does not re-execute the timed solver, because contemporaneous wall time determines whether its extension fits. The pair files preserve the raw policy choice, root candidate actions and probabilities, search metadata, actual chosen action, search or fallback reason, per-decision elapsed time and starting and ending banks.

The summary reports selective win points across both seat-swapped legs (draws contribute half a point), 95% interval grouped by roster, wins/losses/draws, per-arm search and clock outcomes, elective-extension application counts, latency quantiles, minimum estimated bank and the fixed ladder team's score under each method. The prespecified qualification threshold is recorded as `threshold_passed`.

The two critical harness checks are in `tests/test_v5_full_game.py`. They cover roster balance, seat randomness, timer accounting and a complete small-budget pair through both real search arms with independent replay and a tampered-record rejection.

## Verified results

All 96 pairs replayed successfully. Selective won 111 games and lost 81, scoring 57.81% with an approximate 95% interval of 52.94% to 62.69%. Of the 96 pairs, 69 split, 21 went to selective and six to the original. On the fixed ladder team selective won 71 of 96 and the original won 56 of 96. On the opposing teams selective won 40 of 96 and the original 25 of 96. These are the same games counted by seat.

The deeper extension completed on 1,224 of 1,334 selective search requests. All 110 other requests kept the shallow answer to respect the deadline. No decision had to fall back after hitting the outer guard. Across all requests including previews and replacements the 95th percentile time was 8.00 seconds for selective and 4.47 seconds for the original. The smallest estimated bank was 300 seconds. The virtual clock and shared forced-switch policy limit direct comparisons with Showdown.

The lower endpoint passed the predeclared 50% threshold, qualifying the method for a larger training experiment. See `runs/v5_full_game/summary.json` and `runs/v5_full_game/verify.log`.

## Larger training comparison

Use `selfplay/v5_scale.py` to label 64 batches of eight fresh training games, up to 64 decisions per batch. Run `.venv/bin/python -m selfplay.v5_scale label --worker N` for N from 0 through 3, then `fit`, then `evaluate --worker N` for N from 0 through 2 and finally `verify`. Outputs are in `runs/v5_scale`. Earlier position experiments in subdirectories are separate.

Two independent searches of each position supply the move probabilities and their agreement determines its weight. The student and standard continuation both start at the original checkpoint and use the same games. The scale change is four times the training games, with the pilot's eight optimizer updates retained for both models. This isolates additional data at a fixed number of updates. Compare the student with the original and the continuation in 10,000 pairs each without search. Verify the same draws in a third comparison between continuation and original. The 48 development rosters are disjoint from training but have been used to select the search. Keep final evaluation teams reserved.

## Training outcomes

The larger run produced 4,063 weighted decisions from 8,148 search calls. The primary student and standard control each took eight updates. For the secondary run, `selfplay/v5_scale_updates.py` used four groups of 128 games with eight updates each. The student saw the same frozen labels once, in smaller batches. The standard control regenerated its games with the latest weights on the same team and seed schedule, verifying exact agreement in the first group. Later trajectories can differ. Both students started at the original checkpoint.

Each cell gives the student score and an approximate 95% interval over opposing roster matchups. Each comparison used 20,000 games with common team previews and no search. Each run also evaluated control against original for 20,000 games. That makes 120,000 games total. The two runs used different evaluation seeds.

| Updates | Against original | Against standard control |
| --- | --- | --- |
| 8 | 50.11% (49.71–50.51%) | 50.23% (49.82–50.64%) |
| 32 | 49.72% (49.26–50.18%) | 50.13% (49.64–50.61%) |

See `runs/v5_scale/evaluation.json` and `runs/v5_scale/updates32/evaluation.json`. Neither run established a stronger policy.

A further 96 matched pairs used the same selective search on both sides. The eight-update student scored 96–96 against the original, 50% (44.54–55.46%). Both used the original preview, so this tests play after team selection. All games passed replay verification. Run `.venv/bin/python -m offline.v5_student_search --shard N` for N from 0 through 3 then use `--verify`. In `runs/v5_scale/paired_search` the seat marked selective uses student weights, and the original seat uses parent weights. Both run selective search. Retain the original checkpoint.
