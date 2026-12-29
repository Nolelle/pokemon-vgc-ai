# pokemon-vgc-ai

A bot that plays competitive Pokémon doubles on [Pokémon Showdown](https://pokemonshowdown.com),
in the format **[Gen 9 Champions] VGC 2026 Reg M-D** (`gen9championsvgc2026regmd`). It is for people
interested in game-playing AI: each turn both players move at once, and the opponent's items, moves
and stats stay hidden until they are used.

### Ladder rating

| Measure on the public Reg M-D ladder | Elo |
| --- | --- |
| **Official rating** (Showdown profile, 2026-12-29) | **1516** (236 wins, 134 losses) |
| Highest rating shown during a session (2026-12-21) | 1777 |

The official rating is the one to trust. The bot's account is shared by the current champion model
and experimental versions, and the 1777 came during a test of experimental ones. Showdown's
in-session rating also counts games against registered bots that the official rating may leave out.
The account is not in the public top 500, which starts at about 1569. The goal is a sustained 1700.

## Installation

You need:

- Python 3.12 and [uv](https://docs.astral.sh/uv/)
- Node.js 22 or newer
- A stable [Rust toolchain](https://rustup.rs), to build the patched battle simulator
- Git and `patch`

Tested on macOS (Apple Silicon). CI runs on Ubuntu with its own dependency script.

```bash
git clone https://github.com/Nolelle/pokemon-vgc-ai.git
cd pokemon-vgc-ai

# Python packages, for a fresh clone only (see the warning below)
uv sync --frozen --extra dev --extra train

# Patched pikapro simulator
.github/scripts/build_patched_pikapro.sh /tmp/pikapro-wheel
uv pip install --python .venv/bin/python --no-deps --force-reinstall /tmp/pikapro-wheel/pikapro-*.whl

# Pokémon Showdown, at the exact version this project is tested against
.github/scripts/checkout_pinned_showdown.sh ../showdown-pinned --build
export VGC_SHOWDOWN_REPO="$(cd ../showdown-pinned && pwd)"
```

> **Warnings:** `checkout_pinned_showdown.sh` deletes its target folder if that folder is at a
> different version, so do not point it at a Showdown checkout you work in. Running plain `uv sync`
> later replaces the patched simulator; if that happens, repeat the pikapro step.

## Quick start

Play 10 games between the rule-based bot and random moves. This needs no server, account or trained
model:

```bash
.venv/bin/python offline/run_matches.py --direct --p1 vgc --p2 random --n 10 \
  --team teams/md_ladder_01.packed.txt
```

```text
vgc vs random: 10-0-0 of 10 games
  vgc win rate: 1.000 (95% CI [0.722, 1.000])
```

### Running on the ladder

The ladder bot uses a trained model. **Model files are not included in this repository** (`runs/` is
gitignored), so you need your own checkpoint. The current champion is `v4f-sd2` Wave 4.

Always try a local game first. Start a server in the Showdown folder with
`node pokemon-showdown start --no-security`, then run:

```bash
.venv/bin/python ladder/run_ladder.py --local-smoke --n 2 \
  --policy-mode rust-search \
  --policy-checkpoint runs/rust_v4f_sd2_phase_d_v2/policy_wave_0004.pt \
  --team teams/md_ladder_01.packed.txt
```

For public games, set the Showdown credentials below and remove `--local-smoke`. Public play first
checks that the local Showdown copy is current and updates it if needed; pass
`--no-sync-showdown` to turn off the update.

## Configuration

| Environment variable | Needed for | Default |
| --- | --- | --- |
| `VGC_SHOWDOWN_REPO` | Everything that uses Showdown | A path on the author's machine, so set it |
| `VGC_NODE` | Choosing a specific Node.js 22+ program | Found automatically |
| `VGC_SHOWDOWN_USERNAME`, `VGC_SHOWDOWN_PASSWORD` | Public ladder | `.showdown-credentials.json` (gitignored) |
| `VGC_TRACE` | Logging why each move was chosen | Off; always on for ladder runs |
| `WANDB_API_KEY` | Logging training to Weights & Biases | Off |

Main `ladder/run_ladder.py` options (`--help` lists all):

| Option | Meaning |
| --- | --- |
| `--n` | Number of games |
| `--team` | Team file to play |
| `--policy-checkpoint` | Trained model; without it, the rule-based bot plays |
| `--policy-mode` | `rust-search` (model plus look-ahead) or `rust` (model only), among others |
| `--rust-search-mode` | `matrix` (default), or the experimental `mcts` and `hybrid` |

Settings for the rule-based bot live in `PolicyConfig` in [`src/vgc/models.py`](src/vgc/models.py).

## Architecture and tradeoffs

```text
public battle state → sample likely hidden opponent sets → model suggests moves for both sides
                    → simulate those moves two turns ahead → play the best choice
```

| Path | Contents |
| --- | --- |
| `src/vgc/` | Bot, game mechanics, and models and search (`rl/`) |
| `ladder/` | Local and public ladder runner |
| `selfplay/` | Training through self-play |
| `offline/` | Evaluation, readiness checks and experiments |
| `tools/` | Showdown syncing, data export and replay downloads |
| `data/champions/` | Game data exported from Showdown |
| `patches/pikapro/` | Our changes to the pikapro simulator |

- **Two simulators:** Showdown defines the rules, but is too slow for training. The faster Rust
  simulator, [pikapro](https://github.com/spedr/pikapro-engine), does that work and is tested against
  Showdown.
- **Search costs time:** looking ahead makes each decision slower, so the number of moves and hidden
  sets it considers is limited to fit the turn clock.
- **Champions rules differ from standard Gen 9:** use the exported data, not remembered values.

More detail: [model and search](docs/rust_rl_and_search.md), [developer handbook](docs/handbook/README.md),
[model history](docs/transformers/README.md).

## Testing and development

```bash
.venv/bin/ruff check .                      # lint
.venv/bin/python -m pytest                  # unit tests
.venv/bin/python -m pytest -m integration   # real battles; needs Node and Showdown

# Rules, battle-state and legal-move checks
.venv/bin/python offline/check_mechanics_readiness.py --static-only
.venv/bin/python offline/check_battle_state_readiness.py --static-only
.venv/bin/python offline/check_action_readiness.py --static-only
```

Before training or ladder play, run the three checks without `--static-only`. Some integration tests
also need a generated team pool; see [`ci.yml`](.github/workflows/ci.yml).

## Credits

Training and look-ahead search run on [**pikapro**](https://github.com/spedr/pikapro-engine), the fast
Pokémon battle simulator by [spedr](https://github.com/spedr) and the pikapro contributors. This
project uses version 0.3.0 with a few patches of its own. pikapro is MIT licensed; its notice is in
[`patches/pikapro/LICENSE`](patches/pikapro/LICENSE).

It also depends on:

- [**Pokémon Showdown**](https://github.com/smogon/pokemon-showdown), by Guangcong Luo and
  contributors: the battle rules, the ladder, and the game data exported to `data/champions/`. MIT
  licensed; its notice is in [`data/champions/LICENSE`](data/champions/LICENSE).
- [**poke-env**](https://github.com/hsahovic/poke-env), by Haris Sahovic and contributors: the
  Python library the bot uses to talk to Showdown. MIT licensed.

## License and contributing

Released under the [MIT License](LICENSE).

Issues and pull requests are welcome. Branch from `main`, keep each pull request to one change, and
make sure lint and unit tests pass. Fixes to game mechanics should work for all Pokémon, not one
special case, and include a test. Project rules are in [`CLAUDE.md`](CLAUDE.md).
