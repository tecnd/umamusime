# Sampled-futures MCTS tuning

## How it works

Like standard MCTS (`docs/mcts-tuning.md`), this bot decides each turn by running hundreds of simulated future careers from the current position and picking the move that turns out best on average. The problem with standard MCTS in Umamusime is that it gets stuck looking only one decision ahead: every turn, six support cards independently roll where to show up, creating 6^6 = 46,656 possible layouts. With a few hundred simulations, the search tree splinters across thousands of rare layouts and almost never reaches a second decision turn.

Sampled-futures MCTS breaks that logjam with a simple trick. Before thinking about a move, the bot imagines one specific future—rolling where every support card will show up on every remaining turn of the career—and plans as if that imagined future were certain. On the current turn it still sees the *real* card placements, and training fail/success checks remain uncertain coin flips inside the tree.

Because future card placements are temporarily fixed, the next training decision is at most one fail/success roll away. That lets the search tree grow multiple decisions deep instead of stopping at depth one, and it roughly doubles rollout speed because rollouts skip six chance rolls every turn. Once the simulations finish, the bot plays its chosen move on the real game, throws away the imagined future and search tree, and rolls a fresh future on the next turn.

```mermaid
flowchart TD
    A["Real decision turn"] --> B["Imagine card placements for all future turns"]
    B --> C{"More simulations?"}
    C -->|yes| D["Walk down tree, branching only on moves and fail rolls"]
    D --> E["Expand an unvisited leaf and run random rollouts to the end"]
    E --> F["Average final scores back up the tree"]
    F --> C
    C -->|done| G["Play the best move on the real game and discard the tree"]
    G --> H["Real fail roll and real card placements for next turn"]
    H --> A
```

There is an obvious tradeoff: planning against one imagined future makes the bot a little overconfident, as if it knew where cards will land next turn, so close decisions are noisier than in standard MCTS. Resampling a new future on every turn keeps a single wrong guess from compounding across the career. In practice, the gain from looking several decisions ahead dwarfs the noise of imagining one future—this bot scores dramatically higher than standard MCTS and clears Kikuka Sho most of the time.

## Our parameters and why we chose them

Defaults live in `src/umamusime/bots/mcts_sampled_futures.py`. It reuses OpenSpiel's `MCTSBot`, `FastRolloutEvaluator`, and the proven-child final move rule from `src/umamusime/bots/mcts.py`.

- **Imagined futures per decision (`1`, resampled every turn):** Putting the entire simulation budget into one imagined future builds a deeper tree than splitting simulations across multiple futures. Resampling at every turn prevents one unlucky future from steering the whole career.
- **Search budget (`max_simulations = 300`, `n_rollouts = 10`):** Skipping six placement chance nodes per turn makes rollouts about twice as fast, letting us triple the simulation count (with slightly fewer rollouts per leaf) while keeping a full career around 50 seconds. Extra simulations pay off much more here than in standard MCTS because the tree can actually grow deeper with them.
- **Exploration weight (`uct_c = 200.0`):** Carried over unchanged from standard MCTS.
- **Rollout policy (uniform random to terminal state):** Same full-career random playouts as standard MCTS, just evaluated against the imagined placements.

## What else we tried

- **Other simulation/rollout splits** for the same rough runtime (ranging from `1000 × 3` to `150 × 20`): all played at roughly the same strength.
- **One rollout per leaf (`2000 × 1`):** Too noisy—a single random playout is too erratic to guide the tree cleanly.
- **Multiple futures per decision with pooled root visits:** No better than a single future, because dividing the simulation budget meant every individual tree was shallower.
- **Reusing one imagined future for the whole career:** Slightly worse than resampling at every decision, because mismatches between the imagined future and reality accumulate over time.

## What was not explored

- **Re-tuning `uct_c`:** Sampled futures change how tightly sibling values cluster in the tree, so a value other than `200` might perform better.
- **Larger time budgets:** Nothing above roughly 50 seconds per game was tested (for example, running several deep sampled-future searches and voting across them).
- **Non-uniform rollout policies:** Rollouts are still completely random; heuristic or neural guidance was explored separately in `docs/mcts-dqn-tuning.md` and `docs/mcts-selfplay-tuning.md`.
