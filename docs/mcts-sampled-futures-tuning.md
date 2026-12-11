# Sampled-futures MCTS tuning

`bots/mcts_sampled_futures.py` uses the same OpenSpiel `MCTSBot`, uniform
rollouts, and `FastRolloutEvaluator` as `bots/mcts.py`. It differs in what
it searches. The original MCTS bot is unchanged; see `docs/mcts-tuning.md`
for it and for how the bots are benchmarked.

## How the search works

At each decision the bot rolls one placement for every support card on
every later turn, using its search RNG. It then searches a clone of the
state (`UmaState.with_future_placements`) in which those later turns use
the rolled placements instead of placement chance nodes. The current
turn keeps its real placements, and fail/success rolls stay chance nodes.
The tree is thrown away after each decision, and the next decision rolls
a new future.

```mermaid
flowchart TD
    A[Decision on the real state] --> B[Roll placements for turns t+1 to 78<br/>from the search RNG]
    B --> C[Clone the state with those placements<br/>with_future_placements]
    C --> D{300 simulations}
    D --> E[Select down the tree by UCT<br/>branching only on actions and fail rolls]
    E --> F[Expand a leaf]
    F --> G[10 uniform random rollouts to the end of the career<br/>using the rolled placements]
    G --> H[Back up the mean score]
    H --> D
    D -->|done| I[Play the most visited root action]
    I --> J[Real fail roll and real placements for the next turn]
    J --> A
```

## Shipped settings

| Parameter | Value |
| --- | --- |
| Futures sampled per decision | 1, resampled at every decision |
| `uct_c` | 200 (not re-tuned) |
| `max_simulations` | 300 |
| `n_rollouts` | 10 |
| Rollout policy | Uniform random, to a terminal state |

A game takes about 50 s with all four cores busy.

## Why it helps

`docs/mcts-tuning.md` found that the original tree only looks one
decision ahead. Consecutive decisions are separated by six placement
chance nodes (6^6 = 46,656 combinations), which a few hundred
simulations cannot get through. In a sampled future there are no
placement nodes after the root, so the next decision is at most one
fail/success node away and the tree reaches later decisions. Rollouts
are also about twice as fast because they skip six chance nodes a turn.
That makes room for more simulations with fewer rollouts each.

The cost is that the search plans as if it knew the future placements.
One future is a single draw, so close decisions are noisier than with
the original bot. Resampling at every decision keeps that noise from
compounding along one wrong future. The cost has turned out to be much
smaller than the gain from the deeper tree.

Other splits of the same budget, from 1000 × 3 to 150 × 20, played about
as well. One rollout per leaf (2000 × 1) was too noisy. Searching several
futures per decision and pooling their root visits was no better, because
each future's tree got fewer simulations. Rolling one future at the start
of the career and reusing it was slightly worse than resampling.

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

`mcts_sampled_futures.play(seed=seed)` does the same.
