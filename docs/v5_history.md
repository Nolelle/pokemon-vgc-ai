# Public battle history for v5

V5 adds 217 values from the Showdown events visible through the current decision to the existing 1,208-value rich board. The added values distinguish the Encore, previous failure, and Speed examples in the [v4 information audit](v4_information_audit.md). The 1,425-value input keeps the original board first.

## Input contract

Use the same [public history encoder](../src/vgc/rl/public_history.py) for replay prefixes and simulator logs. Pass a public log prefix through the current decision and the rich board for the corresponding player. Seat 0 is `p1` and seat 1 is `p2`. `PublicHistory.observe` tracks only newly received lines. `encode_public_history` can rebuild the tracker from a complete prefix. Suitable sources include a public replay, the simulator spectator log, and the corresponding player's Showdown stream. Private request payloads are ignored by the history tracker. The base rich board can still contain the acting player's own request, which that player is entitled to see.

The suffix contains twelve 18-value rows in the same order as the rich board, followed by one field value. A row matches a current doubles position on the board. The tracker keeps the same active stay through an appearance correction or position swap and clears it on switch, drag, or faint. Bench rows contain zeros.

| Row columns | Public signal |
| --- | --- |
| 0–1 | Last ordinary move and last attempted move, in the same one-based move vocabulary as the rich board. Ordinary moves exclude called and reflected moves and include locked releases. A skip may name a move. Zero means the move is absent or unknown. |
| 2–8 | One-hot outcome for the latest attempt in the current active stay. The possibilities are no reported failure, failure, miss, immunity, block, partial result, and skip. A partial result requires both negative evidence and a separate target with publicly reported contact. No attempt produces zeros. |
| 9–12 | Relative positions reported in the attempt or its outcome, in order of self, ally, opposing slot A, and opposing slot B. Spread moves may set multiple positions. |
| 13–16 | Latest observed order against each current opposing slot when both actors used moves in the same turn with the same base priority. The first pair is outside Trick Room and the second pair is inside it. +1 means the actor moved first, −1 means it moved second, and zero means no comparison. |
| 17 | Most recent visible move or skip rank, divided by four and capped at one. Zero means unobserved. |

The final field is the number of observed weather upkeep messages in the current weather, divided by eight and capped at one. The weather type remains in the rich board. `PublicHistory.correct_search_weather` can replace the legacy weather countdown in a direct-state rich board using the public clock. The helper changes that column only. A search caller still needs a player-visible board for the other columns.

The outcome labels describe the protocol the player saw. They do not reconstruct the simulator's internal move result or the exact effect of Encore on every move. Move order is conditional evidence about Speed. Items, abilities and mid-turn effects can change effective priority and order even when base priorities match. The comparison separates Trick Room contexts and stops carrying evidence when either opponent leaves the field. No exact opposing Speed or hidden weather duration is used by the suffix.

## Verification

```bash
.venv/bin/python offline/check_v5_history.py
.venv/bin/python -m pytest -q tests/test_public_history.py
```

- Encore's last ordinary move is Brick Break in one history and High Horsepower in the other, with matching v4 observations and legal actions.
- The two Brick Break histories differ in their latest visible outcome, immunity versus no reported failure. The move identifier itself matches.
- Public inputs agree before the opponent's private Speed and move differences produce a visible event. The new opposing-slot order becomes +1 or −1 when the same-base-priority order reverses.
- Three visible rain upkeeps produce 0.375 with and without a hidden Damp Rock. Full public v5 inputs agree. The legacy direct-state clocks originally differ, and the public correction makes the corresponding clocks agree.
- Simulator public-view and Showdown channel inputs agree in the witness cases. An additional mirrored check verifies seat orientation.

These checks verify the represented information and its visible boundary. Candidate coverage, decision quality and battle strength require separate evaluation.
