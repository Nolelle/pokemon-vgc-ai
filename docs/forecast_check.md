# How much of V5's early forecast error could be fixed?

Status 2026-12-23: marks fixed, not run. Measurement only: no training, no ranked games.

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
