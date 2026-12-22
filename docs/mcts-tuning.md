# MCTS tuning

## How it works

Monte Carlo Tree Search (MCTS) has no pre-trained brain. Instead, whenever it faces a decision, it tries out imaginary futures from the current state to see which move tends to lead to the highest career score.

It builds a search tree by repeating the same four-step loop—called a **simulation**—over and over from the current turn:

1. **Choose a branch to investigate.** Starting from the current decision, the bot picks a move using a formula (UCT) that balances two competing instincts: re-checking moves that have looked good so far (*exploitation*) and trying less-tested moves in case one turns out better (*exploration*). A single knob, `uct_c`, controls how adventurous it is.
2. **Expand the tree.** Once it walks down into a situation it hasn't visited yet, it adds a new node to its tree.
3. **Play out randomly (rollout).** To estimate how good that new situation is, the bot finishes the rest of the career by picking legal moves completely at random—along with random card placements and training fail/success checks—until the career either finishes turn 78 or ends on a failed race. It repeats this several times and takes the average final score.
4. **Update the record.** It walks back up the tree to the current turn, updating the visit count and running average score for every move along the way.

After running all its simulations, the bot picks the move it investigated the most (with a safeguard for guaranteed outcomes, described below).

```mermaid
flowchart TD
    A["Decision turn"] --> B{"More simulations?"}
    B -->|yes| C["Walk down tree balancing good moves and less-tested moves (UCT)"]
    C --> D["Expand an unvisited branch"]
    D --> E["Run uniform random rollouts to the end of the career"]
    E --> F["Average final scores back up the tree"]
    F --> B
    B -->|done| G["Play the most-visited move (or a higher-scoring proven move)"]
    G --> H["Real fail roll and real card placements for next turn"]
    H --> A
```

### Why standard MCTS hits a wall in Umamusime

Between one training decision and the next, the game rolls an optional training fail/success check and then independently rolls where each of the six support cards shows up. Each card has 6 possible outcomes (one of the five facilities, or away), giving 6^6 = 46,656 possible card layouts every single turn.

Standard OpenSpiel MCTS represents every card roll as its own chance node in the tree and samples one path per simulation. With a few hundred simulations, the search almost never lands on the exact same layout twice, so it virtually never walks far enough down one branch to reach a *second* decision turn. In practice, standard MCTS is a **one-decision look-ahead** judged purely by random playouts.

On top of that, random playouts have no idea how to prepare for upcoming race gates. In testing, none of 2,000 random playouts from the opening turn even got past Kikuka Sho—most died much earlier. That means rollouts mostly measure how well a move scores over the next race gate or two rather than across a full career. As a miniature example of this blind spot, at a mid-career turn where stamina was well short of Kikuka Sho and every training had a 0% fail chance, the search still unanimously chose Rest because random playouts didn't live long enough to feel the upcoming stamina check.

Because of this structural ceiling, there is very little headroom left in standard MCTS with uniform random rollouts. A separate bot (`src/umamusime/bots/mcts_sampled_futures.py`, documented in `docs/mcts-sampled-futures-tuning.md`) tackles the card-placement bottleneck directly by searching on imagined futures.

## Our parameters and why we chose them

Defaults live in `src/umamusime/bots/mcts.py`. Career randomness and search randomness use separate RNGs (`split_rngs`) so changing search settings never reshuffles the career's card placements or fail rolls.

- **Exploration weight (`uct_c = 200.0`):** Standard MCTS defaults like `uct_c = 2` assume win/loss scores between 0 and 1. Umamusime scores are in the thousands, and competing moves often differ by tens of points. At `uct_c = 2`, the very first rollout overwhelmed the exploration term and dumped roughly 94% of all root visits onto a single move. Raising `uct_c` to `200` matches the score scale so the search meaningfully tests alternatives without spreading visits too thin.
- **Rollout horizon (full career, uniform random):** Running rollouts all the way to a race failure or turn 78 beat short cutoffs (like 6 turns) decisively. Even though random playouts rarely finish a career, running to termination at least lets them feel the penalty of failing upcoming races instead of chasing immediate stat gains blindly.
- **Search budget (`max_simulations = 100`, `n_rollouts = 15`):** Keeps a game around 40 seconds while averaging out rollout noise at each leaf. Spending 5× as much compute (`500 × 15`, pushing full careers past 5 minutes) produced no reliable score gain and did not improve Kikuka Sho survival. On saved mid-career states, `100 × 15` already picked the same move almost every time—and the same move as a `700 × 15` search.
- **Fast chance sampling (`FastRolloutEvaluator`):** Rollouts sample chance outcomes using a simple cumulative-sum helper (`sample_outcome`) instead of `numpy.random.choice(..., p=...)`, avoiding NumPy's per-call validation overhead. With many chance nodes per turn, that validation cost otherwise dominated search time. The rollout probabilities themselves are identical.
- **Final move choice (most visited, unless a proven move scores higher):** We do not use OpenSpiel's default `best_child()`. That helper assumes win/loss games and ranks *any* move with a proven positive final score above every unproven move, regardless of visits or value. Since every Umamusime score is positive, on the final turn or right before a career-ending race it would pick a weak zero-fail move (like Rest) over a much stronger training with a small fail chance. (`solve=False` doesn't prevent this, because OpenSpiel still marks direct terminal outcomes as proven.) Our chooser compares the most-visited unproven action against the best proven action by mean value.

## What else we tried

- **Much larger search budgets (`500 × 15`, and single-state checks at `700 × 15`):** Pushed full careers past a 5-minute budget without separating from `100 × 15` on average score or Kikuka Sho passes, confirming the bottleneck is shallow look-ahead and blind rollouts rather than sample count.
- **Other `uct_c` values (`2` and `400`):** `uct_c = 2` starved exploration and scored much worse; `uct_c = 400` looked promising on a small seed set but fell behind `200` on a larger 96-seed check.
- **Shorter rollout horizons (`6` turns, `12` turns, and a `48`-turn cutoff):** 6- and 12-turn horizons lost badly to full-career rollouts. A 48-turn cutoff behaved identically to no cutoff, since uniform rollouts almost never survive that far anyway.
- **Different simulation/rollout splits** around ~1,500 total rollouts (from `1500 × 1` to `25 × 60`, tested at the 6-turn horizon): all stayed within noise of each other; `300 × 5` looked slightly ahead on a small run, with finish rates still near zero.
- **Halving simulations (`50 × 15`):** Roughly half the runtime and not clearly worse on a small 32-seed check; we kept `100` for stability.
- **OpenSpiel solver and chance-node flags:** `solve=False` matched `solve=True`, and `dont_return_chance_node=True` (at 140 simulations) did not beat the shipped setup within the same time budget.

## What was not explored

- **Re-tuning `uct_c` at larger budgets:** Skipped once `500 × 15` failed to show a meaningful gain over `100 × 15`.
- **Re-running the earlier sweeps on the current code:** The older 96-seed horizon and `uct_c` sweeps predate `split_rngs`, and the 48-seed budget comparison predates the final-move fix for proven terminal children.
- **Further rollout-speed optimizations:** Profiling showed `is_chance_node()` accounts for roughly a fifth of rollout time, but speeding up uniform rollouts wouldn't overcome the tree-depth and blind-rollout limits.
- **Smarter (non-uniform) rollout policies:** Teaching rollouts to respect race gates was out of scope for the vanilla MCTS baseline; neural-guided search is explored instead in `docs/mcts-dqn-tuning.md` and `docs/mcts-selfplay-tuning.md`.
