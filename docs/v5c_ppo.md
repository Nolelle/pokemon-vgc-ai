# V5 C training efficiency pilot

At 1.5 million games, does one pass of Proximal Policy Optimization (PPO) leave useful learning in the games the policy just played? A second pass can reuse those games. It can also reinforce noise in their outcomes. The pilot checks how much signal survives on separately sampled games.

## What the trainer learns

The simulator records the probabilities of the chosen actions, the predicted value of the position, and the eventual result. Each battle decision's advantage is the terminal outcome minus the recorded value. This tells the optimizer how surprising the result was. It gives the same outcome to every choice on a side of the battle, while subtracting a different value at each position. An early Tailwind and a late double target can therefore both receive credit for a win even if the two choices contributed very differently. PPO uses a ratio of new to recorded probability for the joint choice across both slots.

The trainer shuffles each batch once and takes eight optimizer steps over disjoint pieces. The first and last pieces contribute equal step counts even when decision counts or label counts differ between games. It clips the global gradient magnitude at 1.0. PPO also limits the policy objective's benefit from changing the recorded probability ratio outside [0.8, 1.2] in the direction encouraged by the advantage. These are distinct controls.

## Matched replay

For each completed C seed, load the final parameters and AdamW optimizer state. Collect 80 new self-play training games and 80 separate self-play games from the expanded evaluation rosters. Replay up to four passes over the same training games. Keep behavior probabilities, outcomes and battle advantages fixed. Shuffle separately for each pass. Verify the first pass reproduces the production parameter update on the same batch. The production preview baseline is refreshed each pass.

Measure the policy objective on the recorded actions before and after each pass, plus sampled policy divergence, clipping and value log loss. A positive change in the clipped objective means the updated policy increased probability of choices with positive recorded advantages or decreased probability of choices with negative recorded advantages. Correlations between turns from the same game and the small number of sampled games make this a screening experiment. Policy strength still needs fresh head-to-head games.

```sh
.venv/bin/python -m offline.v5c_ppo
```

Raw measurements are in `runs/v5c_ppo/pilot.json` after successful completion.

## Results

Scores below average the two seeds equally. Higher policy surrogate gain indicates a better fit to recorded advantages. Higher sampled divergence indicates larger policy movements. Each row measures the checkpoint after that pass.

| Passes over the same 80 games | Training surrogate gain | Held-out surrogate gain | Training divergence | Held-out divergence | Training action ratios clipped |
|---:|---:|---:|---:|---:|---:|
| 1 | +0.01879 | +0.00064 | 0.00612 | 0.00152 | 5.4% |
| 2 | +0.03439 | −0.00024 | 0.02069 | 0.00296 | 14.1% |
| 3 | +0.04347 | −0.00218 | 0.03599 | 0.00454 | 20.2% |
| 4 | +0.04907 | −0.00377 | 0.05101 | 0.00777 | 26.0% |

Both seeds had a worse held-out surrogate after four passes than after one. The held-out values were −0.00634 and −0.00120 at pass four. Training value log loss fell from 0.40764 to 0.36968, and held-out loss went from 0.44730 to 0.44643. This pilot shows a growing training fit with little corresponding value gain on separate games.

The original pass triggered gradient clipping on all 16 minibatches, with mean norms of 4.82 and 3.95 before the 1.0 threshold. Across four passes clipping activated in 61 of 64 optimizer steps, and advantage standard deviations ranged from 0.68 to 0.81 across the four datasets. The network receives substantial updates even with one pass. This makes improving or testing the learning signal a higher priority than automatically increasing batch reuse.

Each seed uses a single small batch of 80 self-play games per split. The standard trainer uses 200 games and a mixture of current and historical policies. The expanded rosters also change the distribution from the training batch. The observed held-out surrogate losses are small. This pilot supports a training hypothesis, and a strength comparison needs multiple rollouts and matched evaluation battles.

The continuation optimizer and first-pass parameter parity checks passed for both seeds. Six focused repository tests and the lint check passed.
