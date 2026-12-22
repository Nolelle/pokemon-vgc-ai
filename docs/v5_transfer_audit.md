# Why the offline improvement did not transfer cleanly to ladder games

The selective search won 43 of 100 public games, compared with 55 of 100 for the original V5 C search. The previously confirmed offline gain was +0.82 percentage points per fixed position. These trials measured different populations and different outcomes. None of the 70 distinct opposing six-species rosters seen on the public ladder was present in the 48-roster offline evaluation pool.

The public result disfavors immediate deployment. It is also too dependent on the opponent and roster schedule to identify a general loss of search strength. Comparing each repeated opponent-and-roster combination at the same weight across arms reduces the estimated gap from −12 points to −1.1 points, with substantial uncertainty.

## Evidence and scope

The analysis uses the saved 200-game A/B ladder log, state replays and decision traces from the ten alternating 20-game ABBA cycles, alongside all 1,536 positions and 48 independent terminal continuations per position from the eight final offline panels. The original six-layer V5 C checkpoint and own team were fixed in both evaluations. Species rosters are compared unordered and collapsed to base species, even for regional and Mega forms. Therefore even the measured overlap is a generous definition of team similarity. Open team sheets were rejected and opponent sets were mostly hidden. No game, simulation or policy inference was run.

The analysis reproduced the published 10-second offline result exactly from the saved terminal outcomes. The original scored 74.95%, selective 75.77%, with 315 changed choices. These are outcomes from common starting positions against frozen model continuations and their sampled random outcomes. The public comparisons are games against opponents who can choose different teams and change their behavior. Only the ladder outcome is a whole-game score.

## The populations barely overlap

| Largest overrepresented public species | Public games | Offline positions |
|---|---:|---:|
| Archaludon | 36.0% | 4.2% |
| Pelipper | 33.0% | 6.3% |
| Gholdengo | 31.5% | 6.3% |
| Grimmsnarl | 26.5% | 2.1% |
| Staraptor | 27.0% | 8.3% |
| Charizard | 32.0% | 16.7% |

Regigigas appears in 14.6% of offline positions and zero public games. Farigiraf and Regieleki each appear in 18.8% of offline positions, versus 5.0% and 5.5% on the ladder. The most similar offline roster shares only two, three or four species with each actual ladder team.

| Maximum overlap with any offline roster | Original wins/games | Selective wins/games | Gap |
|---|---:|---:|---:|
| Two species | 22/33 | 19/32 | −7.3 pts |
| Three species | 21/45 | 20/55 | −10.3 pts |
| Four species | 12/22 | 4/13 | −23.8 pts |
| Five or six species | 0 games | 0 games | — |

The four-overlap stratum accounts for eight of the 12 fewer selective wins, although the arms played different numbers of games there. Averaging the offline paired gain over the nearest offline rosters gives +0.47 points for rosters actually scheduled against original and +0.36 for those against selective. This is an extrapolation across different opponents and positions. It cannot establish that the offline gain would survive on actual ladder teams.

## Repeated opponents make the nominal 200 games less independent

The 200 games covered 37 accounts, 70 six-species rosters and 81 distinct account-roster combinations. One account, SunRainCoach, played 51 games. There were 191 games against an account encountered more than once, 161 against a repeated roster and 153 against a repeated account-roster combination.

| Public comparison | Common groups | Original/selective games retained | Equal-group gap | Overlap-weighted gap | Equal-group 95% interval |
|---|---:|---:|---:|---:|---:|
| Same opponent | 24 | 91/91 | −16.3 pts | −6.9 pts | [−36.9,+5.0] |
| Same roster | 20 | 70/67 | −1.6 pts | −2.6 pts | [−28.0,+25.0] |
| Same opponent and roster | 21 | 64/60 | −5.2 pts | −1.1 pts | [−27.0,+17.2] |

For each common group the analysis subtracts original win rate from selective win rate, then averages the differences. Equal weighting treats each shared matchup alike. Overlap weighting uses the smaller of that matchup's two game counts, which limits the influence of schedules dominated by one arm. The intervals resample entire groups in 20,000 seeded draws. A matching group still allows different hidden movesets, leads, ratings, random outcomes and tactical play.

The raw gap within the shared account-roster groups was −8.4 points (31/64 versus 24/60). Raw games outside shared account-roster groups had a −19.2-point gap (24/36 versus 19/40). Both uneven sampling within shared groups and the unmatched games contribute to the raw gap. Even the matching estimates are wide enough to admit meaningful benefit or harm.

The three most repeated opposing rosters accounted for 81 games.

| Opposing six-species roster | Original | Selective | Gap |
|---|---:|---:|---:|
| Archaludon, Charizard, Garchomp, Gholdengo, Grimmsnarl, Pelipper | 14/16 | 8/13 | −26.0 pts |
| Excadrill, Gholdengo, Milotic, Sinistcha, Staraptor, Tyranitar | 2/14 | 2/15 | −1.0 pt |
| Archaludon, Charizard, Grimmsnarl, Pelipper, Swampert, Venusaur | 4/11 | 8/12 | +30.3 pts |
| Remaining rosters combined | 35/59 | 25/60 | −17.7 pts |

The first Charizard roster accounts for six of the 12 fewer wins, partly offset by four more wins on the Swampert/Venusaur roster. Importantly the three most frequent rosters together account for only two of the 12 missing wins. The remaining rosters are the larger source of the deficit. Removing SunRainCoach entirely makes the gap worse (49/75 versus 33/74, −20.7 points). Thus one unusually difficult repeated opponent did not produce the loss.

Species-level screens suggest additional areas for review, including Raichu-containing rosters (7/12 versus 4/17), Kingambit (11/19 versus 7/20), Heatran (8/14 versus 6/17) and Gholdengo (17/32 versus 11/31). These categories overlap and were selected after seeing the games. They cannot each be assigned credit or blame for the same lost game.

## Preview, mirrors and battle phase

Both public arms used the same neural team preview, with search disabled at team selection. Nevertheless the arms faced different teams and used different leads and four-Pokémon selections. There were no exact six-species mirrors in the original arm and one in selective, a loss. Rosters sharing at least three species with our own team scored 10/19 for original and 9/17 for selective. Close mirrors do not explain the overall gap.

| Our initial two Pokémon | Original | Selective | Offline positions using this lead |
|---|---:|---:|---:|
| Salamence + Sneasler | 21/36 | 13/34 | 36.4% |
| Froslass + Sneasler | 22/36 | 20/32 | 19.4% |
| Froslass + Rillaboom | 2/14 | 2/15 | 2.3% |
| Heatran + Sneasler | 3/5 | 1/7 | 4.7% |
| Primarina + Sneasler | 2/3 | 0/3 | 18.7% |

Salamence/Sneasler accounts for eight of the raw win deficit, whereas Froslass/Sneasler scores almost identically by win rate. The offline paired gain on Salamence/Sneasler positions was +1.16 points. The discrepancy is therefore visible even among the same own lead pair. This is a lead-level association only, because opponent leads, sets and subsequent decisions differ. Froslass/Rillaboom is rare offline but accounts for 29 public games, most against strong opposing teams.

The offline study examined only simultaneous move requests on turns 2–5, with no turn-one setup choices and no forced-switch or late-game choices. The live searches covered the whole battle. Of 965 selective non-preview decisions, only 345 (35.8%) were ordinary moves on turns 2–5, with 345 successful selective extensions. The other 620 decisions comprised 100 turn-one moves, 114 ordinary moves on turn six or later and 406 other requests. Selective extended 788 decisions total; 443 of those extensions occurred on decision types or turns outside the original offline evaluation coverage. Position scores cannot show whether those extra changes help, nor whether early search changes move later games into harder or easier positions.

## Time and opponent strength

The public games ran across a continuous 5-hour 41-minute window in ten matched 20-game cycles. Selective was behind in seven cycles, ahead in two and tied in one. Resampling complete cycles gives a −12 point estimate with an approximate 95% interval of [−23,−1]. Because the same accounts and rosters recur in multiple cycles, the cycle interval is not a full correction for repeat encounters. Resampling by opposing account instead gives [−31.9,+1.8], and by opposing roster gives [−28.2,+4.0].

Opponent mean ratings were 1493.9 for original and 1503.7 for selective, about ten points apart. Using each recorded starting rating and opponent rating in the standard Elo expected-score formula gives 47.63% expected for original and 46.63% for selective, explaining about one point of the twelve-point raw gap. The descriptive rating residual gap is −11.0 points. It is not a causal adjustment, since rating evolves under the shared experiment and cannot account for roster difficulty. Within the common account-roster groups, selective faced opponents about 31 rating points stronger on average (1519 versus 1488).

Clock traces recorded no outer deadline fallbacks in either arm. Selective did spend longer on decisions (median 3.47 seconds versus 1.55 seconds). Shallow search was trimmed on 177 of 965 selective non-preview decisions and 176 of 1,029 original decisions. These facts weaken a direct timeout explanation for the observed win-rate gap, while leaving timing-dependent choices and battle-state distribution shift open.

## Interpretation

The original ladder score is the appropriate current operational baseline. These data provide several reasons to examine transfer before discarding the offline result or promoting selective search:

1. The offline opponent rosters were entirely disjoint from the actual ladder rosters, with especially large underrepresentation of several frequent species.
2. The offline objective chooses a single action from a frozen source trajectory against a model, whereas live search changes whole trajectories, often at decision types absent from the offline study.
3. The public result is sensitive to how repeated account-roster matchups are weighted. It contains a genuine observed win deficit, but the matched comparison remains imprecise.

To distinguish those explanations, evaluate both searches on the same publicly observed six-species roster schedule (or a separately held-out ladder-like roster pool), paired across seats, seeds and preview choices, in complete games. This directly tests the effect of search on trajectories, including turn one, switches and late games. Replay-derived rosters should remain public and hidden opponent sets must be sampled using the existing public information interface. Retain the original checkpoint and report results by roster as well as overall. Replay outcomes alone cannot identify how a different choice would have played out.

Reproduce with `.venv/bin/python -m offline.v5_transfer_audit`. The output `runs/v5_transfer_audit/summary.json` contains all strata, matched-group summaries, uncertainty estimates and distributions. `runs/v5_transfer_audit/games.json` records per-game grouping labels and parsed decision evidence.
