# Regulation M-D evaluation pools

The expanded pool has 48 teams for comparing checkpoint and search changes. A second pool has 48 teams reserved for the final confirmation. Neither pool shares five or six base species with a team in the checked training and past evaluation inventories, or with a team in the other pool. The checks ignore team order and use the base species, so a change in form, moves, or item alone cannot make a lineup new.

| Source | Expanded | Final |
| --- | ---: | ---: |
| Recorded Open Team Sheets with inferred Stat Points | 10 | 0 |
| New combinations of complete sets from recorded sheets | 38 | 48 |
| Total | 48 | 48 |

Both pools contain 11 Tailwind, 9 Trick Room, 8 sun, 8 other, and 4 each rain, sand, and snow teams. Weather takes precedence in the label, followed by Trick Room and then Tailwind. Each synthetic team uses between two and four complete sets from each of two same-style source teams. The source banks for synthetic teams use separate groups of players and rosters. All emitted teams passed both the pinned Pokémon Showdown validator and the Rust simulator validator for Regulation M-D.

## What is held out

The checked input inventory contains 1,236 distinct base-species rosters from training manifests, prior holdouts and sheet pools, and the repository's packed ladder teams. The builder cross-checks local Rust checkpoint run settings for training and holdout manifest paths. The ten recorded teams also have different source replay identifiers from the known Regulation M-D input manifests. One recorded team per player and one per replay was allowed. The observed teams still came from players represented elsewhere in the archive.

The independent preview scan found 2,978 distinct rosters in local Regulation M-D replays through December 10, 2026, Coordinated Universal Time. No synthetic team shares all six base species with an archived preview. Eight expanded synthetic teams and 13 final teams share exactly five base species with at least one archived preview. The recorded sheets match their own replay previews, as expected.

The evaluation checks transfer to new team compositions. The search priors already used replays from this archive, and the complete sets used in the recombinations can recur in training data. Open Team Sheets hide Stat Points, so the builder estimates them from each Pokémon's species, nature, and move categories. Team quality and prevalence on the live ladder remain unmeasured. Rare styles share more source material. For example, all four final rain teams were constructed from the same two source sheets. Treat games from these pools as evidence about this slate of teams.

Keep the final pool out of training, tuning, and checkpoint selection. Freeze the chosen checkpoint, search configuration, game schedule, and pass criterion before playing it.

## Build and verify

```sh
.venv/bin/python tools/build_md_evaluation_pools.py
.venv/bin/python tools/build_md_evaluation_pools.py --verify
```

The default output directory is `data/selfplay/md_evaluation_20261211/`. It holds `expanded_manifest.json`, `final_manifest.json`, their packed teams, and `audit.json`. The audit records checked inputs, source counts, overlap counts, and fingerprints. The builder refuses to overwrite a frozen output directory. Build into a new directory with `--out` to compare against an existing copy. Build and verification require the local replay archive and historical team manifests and files, which are ignored by Git.
