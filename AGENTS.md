# pokemon-vgc-ai

Pokemon Showdown VGC bot for `gen9championsvgc2026regmd` -- "[Gen 9 Champions] VGC 2026
Reg M-D": doubles, bring-6-pick-4, level 50, Megas allowed. The format offers mutual-
consent Open Team Sheets, but the bot rejects them and assumes no opponent sheet on the
Bo1 ladder. Backed by the local Showdown checkout's `champions` mod, not vanilla gen9.

**Read [CLAUDE.md](CLAUDE.md) for the full handbook** (Champions quirks, gates, exact
mechanics, closed experiments, commands). When this file and CLAUDE.md disagree,
CLAUDE.md wins. Human overview: [README.md](README.md).

The live format id is `vgc.config.FORMAT_ID`. Champions v1.3.0 data was exported for M-D
from Showdown `7aa073fb2e466ad984fa24619312f87e42543a46` (422 legal species/formes,
178 items, 520 moves, 234 abilities). As of 2026-12-05, `data/usage/set_priors.json` blends
1,797 rated M-D replays and 39 OTS teams with 106 M-C fallback species (`set_priors_regmc.json`
and `gen9championsvgc2026regmc-1760.json` chaos fallback until Jan 2027); fold new rated
M-D games in incrementally. Goal: 1700+ Elo on the public M-D ladder; offline checks do
not establish that.

## Testing and iteration preference (2026-09-07)

Prioritize getting the battle bot running and iterating on data and training. Do not
write unit tests for everything. Add tests only for critical behavior where a failure
would invalidate a run, silently corrupt its evidence, or stop the bot from playing.
Examples include public/private information boundaries, training/evaluation separation,
legal battle choices, correct model loading, and essential training/battle execution.

Prefer existing checks and small end-to-end trial runs over expanding the test suite.
For low-impact helpers, formatting, routine plumbing, and reversible changes, use a
quick manual check and debug problems when they occur. Do not add tests that merely
repeat implementation details or delay a useful experiment to chase exhaustive coverage.
Run the checks affected by a change; broaden testing when a failure or material risk
justifies it. Preserve critical readiness checks and honest strength measurements.
This preference does not require deleting existing tests or relaxing release criteria.

## Root-cause engineering (general, non-rule-based solutions)

When diagnosing any bug, loss pattern, or blind spot:

- **Fix the underlying root cause, not the surface symptom.** Never stop at patching a specific replay, species, or edge case after seeing one failure.
- **Keep fixes general and mechanism- or data-driven.** Solutions must work across arbitrary Pokémon, items, moves, abilities, and future formats — never hardcode species/move rule lists, ad-hoc tuning constants, or replay-specific band-aids when a general statistical or engine-level deduction solves the whole class of failures.
- **Lock fixes with an automated check.** Pair structural changes with an invariant, ground-truth oracle, or calibration check so regressions fail loudly instead of silently degrading live ladder play.

## Conventions

- `uv` for the environment (`uv sync --extra dev`); `.venv/bin/python`, never a bare
  `python`. Training code needs `uv sync --extra train` (installs `torch`).
- `src/vgc/` is a proper src-layout package, importable as `vgc` -- not `src.vgc`.
- **ALL game data must come from `data/champions/*.json`.** Stat Points, not EVs.
  Validate teams with `validate-team gen9championsvgc2026regmd`.
- `PolicyConfig` (`vgc/models.py`) is the single frozen-dataclass gate for behavior
  changes. Heuristic weights are frozen as of 2026-08-12.
- `VgcPlayer.decide()` / `decide_teampreview()` are the only methods subclasses should
  override.
- Legacy Node-sim learned Q, opponent-response models, and the pure-RL 100k recipe are
  **closed**. The active playing stack is the patched Rust `pikapro 0.3.0` RL Transformer
  (`v4c`, `policy_version=4`) paired with Rust lookahead search (`--policy-mode rust-search`).

## Cursor Cloud specific instructions

- Dependencies: `.github/scripts/install_python_deps.sh` (locked `dev` extra plus CPU
  torch). Run `.venv/bin/python`. Node 22 is the nvm install under `~/.nvm`;
  `vgc.node.find_node` selects it.
- Pokemon Showdown is checked out at `~/pokemon-showdown` and symlinked to the
  default `SHOWDOWN_REPO` path (`/Users/edmundyu/code/projects/pokemon-showdown`).
  The pin is `data/champions/mechanics_catalog.json`. Set `VGC_SHOWDOWN_REPO` to
  point somewhere else. Refresh with
  `.github/scripts/checkout_pinned_showdown.sh ~/pokemon-showdown --build`.
- Boot starts `node pokemon-showdown start --no-security` on port 8000.
  `offline/run_matches.py` and `ladder/run_ladder.py --local-smoke` use that
  server. `pytest -m integration` starts its own server on port 8000, so stop
  the boot server before that suite.
- `data/selfplay/archetype_pool_150` is not in git. Tests that need it skip
  until `tools/build_archetype_pool.py --variants-per-archetype 25 --seed
  20260901 --out data/selfplay/archetype_pool_150`.
- Public ladder credentials are not required for local tests or smoke battles.
