# V5 C after 1.5 million games

**Keep C as the V5 research baseline.** Across 88,728 new evaluation battles, C beat the starting champion early. From 100k to 1.5M the paired gain against that opponent was 0.37 percentage points [−1.43, +2.16] on development teams and 1.68 points [0.18, 3.18] on expanded teams. Direct checkpoint matches show a similar pattern. A small late gain is plausible. Uniform improvement or a hard ceiling is unproven.

Partner-action conditioning showed the clearest practical benefit. Intact C scored 51.71% against the copy missing that input. Other input removals changed decisions without a clear score advantage. This measures dependence at inference, not how a model trained without those inputs would learn. C still has no demonstrated advantage over matched V4 in the prior final comparison.

**Next decision.** Keep partner conditioning. Test whether training specifically on joint actions improves outcomes over C using equal games, common frozen opponents and direct comparisons on both pools. Require gains across seeds and reserve fresh rosters for confirmation before promotion.

## What the tests measure

The question is how much the additional 1.4 million games bought after the first 100,000. V5 C scales previous-move inputs to one tenth. A is the matched V4 board baseline. Both started from the same champion. The champion is the original untrained-in-this-campaign policy, also a regular league opponent. Beating it is useful but may reflect familiarity.

Both training seeds contribute equally. Each seed gets a new schedule reused across checkpoints, with both players taking each side, matched simulator randomness, the champion choosing both teams' leads and no search. The main comparison uses 2,048 games per seed per matchup on the development pool. The second check uses 2,500 per seed per matchup on the expanded 48-team pool. Both pools have been used for development. The final confirmation pool was left alone.

Ranges are approximate 95% intervals grouped by unordered six-species roster matchup, including repeats across seeds. Differences against the champion subtract paired scores on the same draws. Intervals describe matchup uncertainty. They cannot capture all training variability with only two training seeds. Treat secondary comparisons as exploratory.

## Training diagnostics

Checked all 59,928 batches across eight runs for schedule consistency, eight updates per batch and finite logged training metrics. Below are averages of the first and last three 100k windows across both seeds. Policy drift measures how far action probabilities shifted during an update. Entropy measures how spread out the action distribution was. The last two columns show prediction losses, where lower is better.

| V5 C window | Policy drift | Entropy | Gradient magnitude before clipping | Order loss | Opponent action loss |
|---|---:|---:|---:|---:|---:|
| First 300k | 0.000476 | 0.729 | 3.72 | 0.232 | 0.149 |
| Last 300k | 0.000413 | 0.748 | 3.59 | 0.193 | 0.141 |

Updates continued and choices stayed varied. The order and opponent prediction tasks kept improving. These averages show no obvious collapse. Training-batch scores against the champion rose from 52.0% to 54.1%, but those batches use training teams and learned preview. We use separate battles for strength claims.

## Reading the same battles

Both seeds scored the same 3,952 simultaneous decisions from 256 fresh champion-play games. There were 4,434 labeled own-versus-foe action comparisons. The second slot is conditioned on the recorded first action. The order target describes which Pokémon acted first, which also depends on priority and field effects. It cannot establish exact hidden speed or hypothetical Tailwind reasoning.

| V5 C | Order accuracy | Mean squared order error | Mean squared win prediction error |
|---|---:|---:|---:|
| 100k | 90.58% | 0.0666 | 0.1577 |
| 500k | 91.15% | 0.0625 | 0.1568 |
| 1M | 91.67% | 0.0602 | 0.1574 |
| 1.5M | 92.00% | 0.0589 | 0.1571 |

The order head learned a measurable skill. For the 1,122 comparisons with applicable prior evidence, removing the 24 contextual order inputs raised mean squared error from 0.0478 to 0.0694, roughly 45%. Removing previous move identities alone left overall order accuracy near 92%. Win prediction error barely changed across training. Those targets come from champion play and may differ from outcomes under C's own choices.

For partner coordination, the intervention zeros the representation of the first chosen action in both second-slot scoring paths. The legal joint-action mask still applies. This tests one communication path. It does not remove either Pokémon from the board. The other interventions hide the two previous move identities, the 24 contextual order fields, or the 217 history fields while retaining those 24 contextual fields. None involves retraining.

## Early versus late on the expanded pool

This additional check used fresh matchup draws after the main panel was underway. Scores include 5,000 games per comparison across both seeds.

| Comparison | Seed 1 | Seed 2 | Combined | Approximate 95% interval |
|---|---:|---:|---:|---:|
| C 100k vs champion | 52.12% | 52.00% | 52.06% | 50.93–53.19% |
| C 1.5M vs champion | 52.80% | 54.68% | 53.74% | 52.59–54.89% |
| C 1.5M vs C 100k | 51.04% | 51.48% | 51.26% | 50.10–52.42% |

The paired gain against the champion was 1.68 percentage points [0.18, 3.18]. The direct result barely clears even odds. This is evidence for a modest benefit on this pool. The two pools differ in team composition and matchup draws, so the size of the gain may not generalize.

## Frozen champion

| Model vs champion | Seed 1 | Seed 2 | Combined | Approximate 95% interval |
|---|---:|---:|---:|---:|
| C at 100k | 51.95% | 52.69% | 52.32% | 51.03%–53.61% |
| C at 500k | 54.15% | 52.00% | 53.08% | 51.65%–54.51% |
| C at 1,000k | 51.71% | 51.46% | 51.59% | 50.19%–52.98% |
| C at 1,500k | 52.64% | 52.73% | 52.69% | 51.30%–54.07% |
| A at 100k | 52.98% | 51.46% | 52.22% | 50.88%–53.57% |
| A at 500k | 51.22% | 50.78% | 51.00% | 49.59%–52.42% |
| A at 1,000k | 52.54% | 52.54% | 52.54% | 51.23%–53.85% |
| A at 1,500k | 51.76% | 51.71% | 51.73% | 50.37%–53.10% |

## V5 C checkpoint tournament

| Later vs earlier | Seed 1 | Seed 2 | Combined | Approximate 95% interval |
|---|---:|---:|---:|---:|
| 500k vs 100k | 50.83% | 50.20% | 50.51% | 49.15%–51.87% |
| 1,000k vs 100k | 50.34% | 51.32% | 50.83% | 49.49%–52.17% |
| 1,000k vs 500k | 49.80% | 50.29% | 50.05% | 48.70%–51.40% |
| 1,500k vs 100k | 49.51% | 51.27% | 50.39% | 49.06%–51.73% |
| 1,500k vs 500k | 49.76% | 51.03% | 50.39% | 49.04%–51.74% |
| 1,500k vs 1,000k | 50.59% | 49.76% | 50.17% | 48.79%–51.55% |

## Information removed from the opponent copy

Each row scores intact V5 C at 1.5M against a copy with one intervention. The percentage in parentheses is how often at least one top choice changed in the separate fixed-position audit.

| Removed information | Seed 1 | Seed 2 | Combined | Approximate 95% interval |
|---|---:|---:|---:|---:|
| Previous move identities (8.4%) | 50.15% | 50.78% | 50.46% | 49.45%–51.47% |
| Contextual order (3.4%) | 49.80% | 49.85% | 49.83% | 49.22%–50.44% |
| 217 history fields (9.3%) | 49.95% | 50.49% | 50.22% | 49.21%–51.23% |
| Partner action (13.8%) | 51.66% | 51.76% | 51.71% | 50.63%–52.78% |

## Reproduce

Use the original campaign files and run these modules from the project root. The report recomputes main-panel outcomes from seat winners and checks matching schedules. The repeat checks the expanded panel separately. Raw files, metrics and scores live under `runs/v5_followup/`.

```sh
.venv/bin/python -m offline.v5_followup
.venv/bin/python -m offline.v5_followup_report
.venv/bin/python -m offline.v5_learning_audit
.venv/bin/python -m offline.v5_followup_repeat
```
