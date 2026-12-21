# Handbook

Detail and dated evidence behind the short rules in [`CLAUDE.md`](../../CLAUDE.md). Open a file only
when working on its topic.

- [Champions-mod quirks](champions_quirks.md)
- [Project status as of 2026-12-06, and Regulation M-D data](status_2026-12-06.md)
- [Regulation M-C and earlier phases (historical)](regulation_mc.md)
- [Heuristic engine: damage, evaluator, preview, opponent model](heuristic_engine.md)
- [Fair experiments: multi-team gates](evaluation.md)
- [Closed or parked experiments](closed_experiments.md)
- [Exact Showdown mechanics and the readiness gate](exact_mechanics.md)
- [Mechanics correctness passes and the repeat-Protect rule](correctness_passes.md)
- [Battle parsing audits and the @pkmn/client trial](battle_parsing.md)
- [Exact judge: results, value terms and measured payoffs](exact_judge.md)
- [Calculator-vs-engine sweep](calculator_sweep.md)
- [Mirror fidelity audit](mirror_fidelity.md)
- [Full command list and CI](commands.md)

After a change, run the matching audit: damage, accuracy, speed or a Showdown sync uses the
calculator sweep; battle reading uses the parsing audit; the live rebuild uses the mirror audit.
