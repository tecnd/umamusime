# Sampled-futures MCTS tuning

`bots/mcts_sampled_futures.py` runs the same OpenSpiel `MCTSBot`, uniform
rollouts, and `FastRolloutEvaluator` as `bots/mcts.py`. The difference is
what it searches. At each decision it rolls every support card's placement
for every later turn from the search RNG, then searches a clone of the
state (`UmaState.with_future_placements`) whose later turns use those
placements instead of placement chance nodes. The current turn keeps its
real placements. Fail/success rolls stay chance nodes. A new future is
sampled at every decision.

The original MCTS bot and its settings are unchanged. See
`docs/mcts-tuning.md` for that bot and for the measurement conventions
used here.

## Shipped settings

| Parameter | Value |
| --- | --- |
| Futures sampled per decision | 1 |
| `uct_c` | 200 (not re-tuned) |
| `max_simulations` | 300 |
| `n_rollouts` | 10 |
| Rollout policy | Uniform random, to a terminal state |

A game is about 51 s with all four cores busy (max 62 s on the seeds
below).

## Why it helps

`docs/mcts-tuning.md` found that the original tree is a one-decision
look-ahead. Consecutive decisions are separated by six placement chance
nodes (6^6 = 46,656 combinations), which a few hundred simulations cannot
walk. In a sampled future there are no placement nodes after the root, so
the next decision is at most one fail/success node away and the tree
reaches later decisions. Rollouts also skip six chance nodes a turn: at
the opening decision a determinized 100 × 15 search took 649 ms against
1,330 ms for the original bot.

The cost is that the search plans as if it knew future placements. Any
one future is a single draw, so close decisions are noisier than with the
original bot. At turn 34 of the seed-44 career described in
`docs/mcts-tuning.md` (stamina 416, Kikuka Sho needs 556 at turn 43,
energy 57), the original bot rested in 12 of 12 searches. A determinized
600 × 5 search trained stamina in 7 of 12 searches and rested in 4.

## Results

The 48 paired seeds of `docs/mcts-tuning.md`, all four cores busy. The
original-bot row reproduces that document's 100 × 15 column exactly.
"Passed Kikuka" counts careers that finished or failed a race after
turn 43.

| Setup | Mean score | Median | Passed Kikuka | Finished | Paired vs original | Higher on | Mean / max time |
| --- | --- | --- | --- | --- | --- | --- | --- |
| Original MCTS, 100 × 15 | 4598.9 ± 241.8 | 4238.5 | 29/48 | 3 | — | — | 37.8 s / 54.9 s |
| 1 future, 2000 × 1 | 4416.1 ± 232.9 | 3901.1 | 29/48 | 6 | −182.7 ± 311.5 | 18 | 46.1 s / 66.0 s |
| 1 future, 1000 × 3 | 6050.3 ± 181.0 | 6392.2 | 44/48 | 11 | +1451.4 ± 287.5 | 37 | 53.4 s / 64.3 s |
| 1 future, 600 × 5 | 5907.6 ± 208.4 | 6317.0 | 42/48 | 7 | +1308.8 ± 302.0 | 37 | 47.2 s / 60.1 s |
| **1 future, 300 × 10** | **6167.0 ± 187.6** | **6495.3** | **43/48** | **11** | **+1568.1 ± 236.1** | **38** | **50.8 s / 62.0 s** |
| 1 future, 150 × 20 | 6065.0 ± 220.3 | 6554.5 | 41/48 | 12 | +1466.2 ± 249.2 | 38 | 50.2 s / 61.8 s |
| 2 futures, 300 × 5 each | 5955.3 ± 192.1 | 6395.6 | 42/48 | 8 | +1356.4 ± 291.6 | 37 | 51.0 s / 64.9 s |
| 4 futures, 150 × 5 each | 5578.6 ± 231.4 | 6308.8 | 37/48 | 2 | +979.7 ± 301.2 | 35 | 49.5 s / 61.7 s |

Every one-future split from 1000 × 3 to 150 × 20 is within noise of the
others. Paired against 300 × 10: 1000 × 3 was −116.7 ± 225.4 (higher on
17 of 48), 600 × 5 was −259.4 ± 243.2 (higher on 16), and 150 × 20 was
−101.9 ± 219.1 (higher on 27). 300 × 10 had the highest mean and is
shipped. Only 2000 × 1 broke down:
with one rollout per leaf, random actions and fail rolls make each leaf
too noisy, and the deeper tree does not make up for it.

The gain is not from extra compute. These setups take about a third more wall
time than the original bot, but `docs/mcts-tuning.md` found that 500 × 15
on the original bot (about 5.5× the time) gained only +84.4 ± 340.6 on
the same seeds.

Several futures per decision did not help. With the budget split
evenly and root visits pooled across futures, two futures matched one
(+47.6 ± 238.4 against one-future 600 × 5) and four were worse
(−329.0 ± 289.6, Kikuka passes 37 against 42). Against 300 × 10 they
were −211.7 ± 195.1 and −588.4 ± 224.5. Each future's tree gets
fewer simulations, which costs more than the averaging gains. That
option is not in the shipped bot.

Endings at 300 × 10: Japan Cup 20, finished 11, URA Finale Finals 7,
Kikuka Sho 5, Arima Kinen 3, Tenno Sho (Spring) 1, URA Finale Semifinal 1.
Kikuka Sho deaths fell from 18 to 5. The Japan Cup (503 speed at turn 69)
is now the most common ending.

## Not explored

- `uct_c` was kept at 200. Sampled futures change how values spread
  between siblings, so the best value may differ.
- Budgets above about 50 s per game.
- A rollout policy that is not uniform.

## Reproducing a game

```python
from umamusime.bots import base, mcts_sampled_futures
from umamusime.rng import split_rngs

bot = mcts_sampled_futures.SampledFuturesMCTSBot(
    random_state=split_rngs(seed).bot_rng,
)
result = base.play(bot, seed=seed)
```

`mcts_sampled_futures.play(seed=seed)` does the same. The sweep harness
is not in the repo. The variants in the table were the same search with
other `max_simulations` and `n_rollouts`; the multi-future rows split the
simulations across futures and picked the action with the most pooled root
visits, breaking ties on pooled total reward. Seeds 553861838,
321477558, 708916399, and 3414207265 give 7217.6, 2728.1, 6339.0, and
6543.1 at the shipped settings.
