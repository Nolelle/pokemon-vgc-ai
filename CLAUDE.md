# pokemon-vgc-ai

Pokemon Showdown VGC bot for `gen9championsvgc2026regmd` -- "[Gen 9 Champions] VGC 2026
Reg M-D": doubles, bring-6-pick-4, level 50, Megas allowed. The format offers mutual-
consent Open Team Sheets, but this bot rejects them and assumes no opponent sheet on the
best-of-one ladder. Backed by the local Showdown checkout's `champions` mod (see
`config/formats.ts` in that repo), not vanilla gen9.

This file holds the rules that apply to every session. Evidence, dated results and bug
histories live in [`docs/handbook/`](docs/handbook/README.md): open the file for the topic you
are working on, and put new results there or in `docs/`, not here.

## Current state (2026-12-21)

- **Goal:** a sustained 1700+ Elo on the public Reg M-D ladder.
- **Champion:** `v4f-sd2` Wave 4, `runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt`, played with
  `--policy-mode rust-search`, the default `"matrix"` search and `teams/md_ladder_01.packed.txt`.
  Its clean 60-game run (2026-12-09) went 39-21; the 1758 peak was a temporary in-session
  rating, and the official profile then read about 1407. `v4g` and `v4g-sd1` did not beat it.
- **V5 is experimental and not promoted.** In 400 rated V5 C games (2026-12-21) the calibrated
  8-reply search went 57-43 against 47-53 for the original. The interval includes no
  improvement, so defaults stay unchanged until it is independently confirmed.
- **Stack:** patched Rust simulator `pikapro 0.3.0`, `src/vgc/rl/rust_policy.py` (network),
  `src/vgc/rl/rust_search.py` (search), `selfplay/train_rust_vec.py` (training). See
  [`docs/rust_rl_and_search.md`](docs/rust_rl_and_search.md). Version pins and data counts live in
  `data/champions/mechanics_catalog.json` and the `meta` block of `data/usage/set_priors.json`;
  read them there instead of copying them here.
- Latest work and next step: the end of `.agents/worklog.md`.

## Environment: never run plain `uv sync` in the main `.venv`

`uv.lock` lists the public `pikapro 0.2.0`. Plain `uv sync` (or `uv sync --extra dev`) removes the
patched `pikapro 0.3.0` and `torch`. **This overrides the global "install from the lockfile"
rule.** To install missing locked dependencies safely:

```bash
uv sync --frozen --extra dev --extra train --inexact --no-install-package pikapro
```

If the patched simulator was overwritten, rebuild it from the sibling checkout, which already has
`patches/pikapro/*.patch` applied:

```bash
uv pip install --python .venv/bin/python --no-deps --force-reinstall /Users/edmundyu/code/projects/pikapro-engine/crates/pikapro-py
```

Use `.venv/bin/python`, never a bare `python` (it is not on PATH). `vgc.node.find_node` selects Node
22; override with `VGC_NODE`. `torch` is a `train` extra: the default install must not depend on it.

## Root-cause engineering (general, non-rule-based solutions)

When fixing bugs, blind spots, or live-ladder losses:

- **Address the underlying root cause, not the symptom:** Don't patch just one replay, species, or isolated edge case.
- **General, non-rule-based solutions only:** Fixes must derive from universal game mechanics or statistical/data models across all Pokémon, items, moves, abilities, and future formats — never hardcoded species lists, move exceptions, or ad-hoc tuning constants when a structural solution exists.
- **Verify with an invariant or calibration check:** Every structural fix must ship with an automated check (oracle, negative-evidence boundary, or calibration check such as `offline/check_prior_calibration.py`) that fails loudly if the gap returns.

**Approved exception:** `PolicyConfig.forbid_repeat_protect` is a hand-written rule the owner asked
for (2026-10-10). Keep it. It is not a precedent for other hand-written rules.

## Champions-mod quirks (read this before writing any game-data code)

This is the single most important thing to know about this repo. The champions mod
diverges from vanilla gen9 in ways that will silently produce illegal or wrong output if
you assume vanilla data:

- **Stat Points, not EVs.** Max 32/stat, 66 total across all six stats -- not the
  vanilla 252/510 EV system. Team files in `teams/` already reflect this.
- **178 legal items in Reg M-D** (see `data/champions/items.json`, already filtered to
  `isNonstandard == null`; up from 166 in Reg M-C): **Choice Band, Choice Specs, Choice
  Scarf, Assault Vest, and Rocky Helmet are all legal in Reg M-D**, while Heavy-Duty
  Boots and Eviolite remain illegal. Don't assume any vanilla-VGC item list.
- **Custom mega roster** with mod-specific stats/abilities (`data/champions/species.json`,
  `isMega` + `requiredItem`). Always resolve megas from the exported data, never from
  memory of vanilla mega mechanics.
- **Learnsets differ from vanilla gen9** -- e.g. Chilling Water replaces Scald for at
  least some species (see `tests/test_data_export.py`). Check
  `data/champions/learnsets.json`, don't assume a move is learnable because it is in
  vanilla gen9.
- **Many real-VGC staples are `Illegal` in this mod.** Always validate a team with the
  showdown repo's `validate-team` CLI (below) before trusting it's legal.
- **ALL game data must come from `data/champions/*.json`** (regenerated by
  `tools/export_champions_data.py` from the showdown repo's `champions` mod), never from
  vanilla-gen9 training-data assumptions.

## Rules for fair experiments

Details and evidence: [evaluation.md](docs/handbook/evaluation.md).

- Never tune on one team and confirm on the same team. A new seed is not a new team.
- Use cluster-robust intervals by team (`vgc.evaluation.clustered_interval`), not Wilson, for pools.
- Check the pool's power floor before running, and correct for multiple subgroup checks.
- Win-rate differences count only from a same-session A/B. Cross-session noise is +/-4-6 points.
- Run `--null-test` (both arms identical, must give 50%) whenever the harness changes.
- First ask whether self-play produces the situation. If it is rare, use recorded ladder positions.
- Correctness fixes proven by ground truth do not need a win-rate A/B and are not strength claims.
- Never mix regulations in training data without an explicit `format_id` on every dataset.

## Closed directions: do not reopen without a new hypothesis

Evidence: [closed_experiments.md](docs/handbook/closed_experiments.md).

- Learned Q, opponent-response models and learned-value blending in the legacy Node-sim search.
- The legacy pure-RL 100k recipe. (The current Rust RL stack is separate and active.)
- Belief-aware shortlist (`shortlist_belief_hypotheses` stays 1).
- Replacing poke-env with `@pkmn/client` ([battle_parsing.md](docs/handbook/battle_parsing.md)).
- Fixed multi-turn continuation in the exact judge ([exact_judge.md](docs/handbook/exact_judge.md)).
- M-B-era models do not load on current data and are not approved.

## Exact Showdown mechanics

- `offline/check_mechanics_readiness.py`, `check_battle_state_readiness.py` and
  `check_action_readiness.py` must all PASS or training and ladder play refuse to run.
- The gate promises exact turn results, not good judgement. Do not claim the search is optimal.
- Teachers and live search see public information only, through `vgc.rl.live_mirror`.
- After a Showdown sync or a change to damage, accuracy or speed maths, re-run the
  [calculator sweep](docs/handbook/calculator_sweep.md). After parsing or mirror changes, run
  the [parsing](docs/handbook/battle_parsing.md) or
  [mirror](docs/handbook/mirror_fidelity.md) audit.

More: [exact_mechanics.md](docs/handbook/exact_mechanics.md),
[correctness_passes.md](docs/handbook/correctness_passes.md).

## Commands

Everything else, with explanations: [commands.md](docs/handbook/commands.md).

```bash
# Checks
.venv/bin/ruff check .
.venv/bin/python -m pytest                  # unit
.venv/bin/python -m pytest -m integration   # needs Node and the Showdown checkout

# Readiness gates, then Showdown parity / sync
.venv/bin/python offline/check_mechanics_readiness.py
.venv/bin/python offline/check_battle_state_readiness.py
.venv/bin/python offline/check_action_readiness.py
.venv/bin/python offline/check_showdown_parity.py
.venv/bin/python tools/sync_showdown.py

# Local server (port 8000) and team validation, from the Showdown checkout
cd /Users/edmundyu/code/projects/pokemon-showdown && node pokemon-showdown start --no-security
cat <team>.packed.txt | ./pokemon-showdown validate-team gen9championsvgc2026regmd

# Ladder: always smoke-test locally first; drop --local-smoke for the public ladder
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2 --policy-mode rust-search \
    --policy-checkpoint runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt \
    --team teams/md_ladder_01.packed.txt
```

Public ladder credentials come from `VGC_SHOWDOWN_USERNAME`/`VGC_SHOWDOWN_PASSWORD` or the
gitignored `.showdown-credentials.json`. CI runs lint, unit and pinned-engine tests on every PR;
win-rate gates, training and ladder play stay local on purpose.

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

## Conventions

- `src/vgc/` is a src-layout package: import `vgc`, never `src.vgc`. `ruff` line length is 100.
- `runs/` is gitignored. `data/champions/` is committed and regenerated by one command.
- `PolicyConfig` (`vgc/models.py`) is the single place for behaviour changes: new knobs go there,
  individually commented, not as bare literals. Heuristic weights are frozen as a benchmark.
- Subclasses override only `VgcPlayer.decide()` / `decide_teampreview()` (`vgc/agent.py`). The outer
  methods exist so a strategy bug can never crash or forfeit a battle.
- `vgc/stats.py` and `vgc/damage.py` change only for a genuine bugfix backed by a ground-truth test.
  Strategy belongs in `vgc/evaluator.py` / `vgc/team_preview.py`.
  See [heuristic_engine.md](docs/handbook/heuristic_engine.md).
- For patterns not covered here, check the sibling project `~/code/projects/pokemon-tcg-ai` first.
