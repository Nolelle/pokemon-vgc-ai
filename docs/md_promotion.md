# Six-draw search evaluation gates

The offline challenger uses six random outcomes per simulated action pair. The incumbent uses four. Both use the v4f-sd2 Wave 4 checkpoint, up to eight actions per side, and ten possible opponent setups. An incomplete or failed stage keeps the incumbent. The reserved pool stays closed until two complete expanded-pool comparisons pass.

## Expanded-pool screen and repeat

Use seeds `121203` and `121204` for the screen and its repeat. Each stage has 96 general games and 96 fixed-team games. In general play, the policies swap seats and teams for the second game of each pair. In fixed-team play, both policies take the same seat with `md_ladder_01` in separate games against the incumbent. Both legs start with the same battle seed and action-sampling seed. The repeat changes the initial matchups and random streams while keeping the same team pool, so it checks repeatability on this pool.

Require a general score of at least 54%, a fixed-team difference of at least zero percentage points, and zero error attempts. All 48 pairs per mode must finish. A draw is half a point. The general estimate averages the two challenger results within each pair. The fixed-team estimate averages the challenger-minus-incumbent score within each pair. The 54% threshold is a screening rule. General teams recur in both roles, and the printed general confidence interval groups only by scheduled opponent. The result has limited precision even when a stage passes.

For both modes, the 95th percentile of candidate move-decision time must be at most 7 seconds and the maximum at most 10 seconds, with zero reported search timeouts. The report identifies candidate decisions over 8 seconds for a serial recheck. The fixed-team baseline timings include both sides of the incumbent-versus-incumbent leg. The width instrumentation still captures solved matrices even though the experiment does not expand them.

```sh
.venv/bin/python offline/md_promotion.py report-screen
```

If the screen passes, use a new directory and the same device and thread settings for confirmation. The initial screen uses one CPU and one thread for each library.

```sh
RAYON_NUM_THREADS=1 .venv/bin/python offline/arena_md_width.py \
  --variant-name six_draws --own-limit 0 --opp-limit 0 --candidate-seeds 6 --seeds 4 \
  --device cpu --torch-threads 1 --modes general ladder --seed 121204 \
  --out runs/roadmap_dec12/six_confirm --play
.venv/bin/python offline/md_promotion.py report-screen --stage confirm
```

## Reserved confirmation

After both stages pass, `freeze-final` verifies the code, checkpoint, team pool, device and journal identity. It locks the evidence and the full reserved schedule to `runs/md_six_draws_promotion/final_plan.json`. It returns the plan's fingerprint and creates it without starting a match. A second freeze request fails.

```sh
.venv/bin/python offline/md_promotion.py freeze-final
```

The final general schedule has 24 disjoint two-team matchups. Each matchup has four seeded pairs covering both team orientations and both seats, for 192 games. The fixed-team schedule uses a separate seed and plays four pairs against each of the 48 reserved opponents, for 384 games. The general estimate groups results by matchup and the fixed-team estimate groups by opponent. The approximate two-sided 95% confidence intervals use a Student t critical value for the number of groups. They quantify variation across this test slate. Some reserved teams draw on the same source sheets, and the pools do not measure opponent prevalence or live ladder strength.

Final evidence passes when the general lower bound exceeds 50%, the fixed-team estimate is positive, its lower bound exceeds −5 percentage points, and both timing and integrity checks pass. Run the entire frozen schedule before judging the result. An interruption can resume with the same fingerprint and settings. A journal containing an error attempt fails the integrity check even if a later retry finishes the game.

Only when explicitly proceeding with the reserved comparison, pass the fingerprint returned by `freeze-final` to `play-final`. Future reports use the same fingerprint.

```sh
.venv/bin/python offline/md_promotion.py play-final --confirm-freeze "$FREEZE_ID"
.venv/bin/python offline/md_promotion.py report-final --confirm-freeze "$FREEZE_ID"
```

The runner uses an offline clock. The eight-second width budget only constrains expansion, which is disabled for the challenger. Before any live use, run a separate serial clock trial without competing jobs on the target hardware, using current request deadlines and realistic battle positions. Recheck all offline decisions over eight seconds, verify the elapsed time against each request's own budget, and check for emergency choices and budget trimming. A passing offline report does not change the checkpoint or live settings.
