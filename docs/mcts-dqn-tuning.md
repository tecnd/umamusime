# MCTS over DQN tuning

## How it works

Standard MCTS is slow and short-sighted because it judges positions using random playouts. A trained DQN (`docs/dqn-tuning.md`) is fast and understands long-term goals like race gates, but during a game it simply trusts its first gut reaction without checking what happens next.

MCTS over DQN combines the two. It runs a tree search like MCTS, but replaces random rollouts with the frozen, pre-trained DQN (`dqn_checkpoint.pt`). Whenever the search reaches a new decision state, it asks the DQN two things:

1. **Which moves look most promising to check first?** The network's per-move scores (Q-values) are turned into probabilities called **priors**, guiding early exploration toward sensible moves.
2. **How many points is this career on pace to finish with?** Because our DQN trains without discounting (`gamma = 1.0`), its Q-values predict the remaining score still to come. Adding the points already earned to the network's best Q-value gives an instant estimate of the whole career's final score—no random playouts needed.

Each simulation picks a move using **PUCT** (a variant of UCT that weights exploration by the network's priors), simulates the real game's randomness (an optional training fail/success roll and next turn's six support-card placements) until the next decision or end of the career, asks the DQN to score that resulting state, and averages the result back up to the root.

```mermaid
flowchart TD
    A["Decision turn"] --> B["Ask frozen DQN for move priors and starting estimates"]
    B --> C{"More simulations?"}
    C -->|yes| D["Pick a move balancing value and DQN priors (PUCT)"]
    D --> E["Simulate real fail roll and next turn's card placements"]
    E --> F["Score resulting state: points so far + DQN's best remaining score"]
    F --> G["Average that score back up the tree"]
    G --> C
    C -->|done| H["Play the most-visited move"]
    H --> I["Real fail roll and real card placements for next turn"]
    I --> A
```

### What the search is actually doing

Just like standard MCTS, consecutive decisions are separated by 6^6 = 46,656 possible support-card layouts. Across 300 simulations, almost every simulation lands on a next-turn state the tree has never seen before (in spot checks, 300 simulations created 298–300 distinct next-turn nodes and revisited at most two of them).

That means this bot is *not* planning many turns deep. Instead, it acts as a **one-step look-ahead**: for each candidate move today, it tries out dozens of realistic next turns and averages "actual score next turn + what the DQN thinks the next turn is worth." That reality check through the game's actual chance outcomes reliably corrects errors in the DQN's direct single-shot guess, consistently beating greedy DQN and finishing nearly every career—all in just a few seconds per game.

The self-play bot (`src/umamusime/bots/mcts_selfplay.py`, documented in `docs/mcts-selfplay-tuning.md`) builds directly on this search by training a dedicated value network on the search's own games.

## Our parameters and why we chose them

Defaults live in `src/umamusime/bots/mcts_dqn.py`.

- **Custom PUCT tree instead of OpenSpiel's `MCTSBot`:** OpenSpiel's `MCTSBot` values any unvisited child at `0`. Because visited moves here are valued in the thousands of points, the very first move `MCTSBot` tried kept every subsequent visit—causing the search to play identically to greedy DQN on every turn. Our own small tree initializes every unvisited move to the DQN's own estimate (`score so far + Q(s, a)`), so alternatives compete fairly on the real score scale.
- **Frozen DQN checkpoint (`dqn_checkpoint.pt`) evaluated in PyTorch:** Nothing trains the network here. We call the PyTorch network directly (in `float32`) for simpler code, keeping a full career around 7.5 seconds.
- **Prior temperature (`PRIOR_TEMPERATURE = 50.0` score points):** Controls how sharply the softmax turns the network's Q-values into move probabilities. At `50` points, early visits focus on competitive actions while still checking close runners-up.
- **Exploration weight (`UCT_C = 1000.0` score points):** Matches the thousands-of-points scale of career scores. Values from `300` to `1000` were statistically indistinguishable; `1000` finished slightly more careers and held up cleanly on fresh confirmation seeds.
- **Simulation budget (`MAX_SIMULATIONS = 300`):** Fast and already near the ceiling of a one-step look-ahead. Because the search almost never revisits a next-turn state, extra simulations only smooth out the average over random next turns—and 300 is already close to converged.
- **Real chance sampling (`sample_futures = False`):** Unlike plain MCTS, we do not freeze one imagined future of card placements. The DQN's values already encode long-term look-ahead, so locking onto a single imagined future just biases the search without helping.
- **Final move choice:** Most visited root action, breaking ties by highest mean value.

## What else we tried

- **OpenSpiel's `MCTSBot`:** Collapsed completely into greedy DQN because unvisited actions were valued at `0`.
- **Sampled placement futures (`sample_futures = True`, tested at `uct_c` `200` and `1000`, plus a uniform prior):** Scored no better than searching real chance outcomes and took longer. Switching from Q-softmax priors to a uniform prior hurt further.
- **Other `uct_c` values (`300` and `3000`):** `300` performed within noise of `1000`; `3000` over-explored and scored worse.
- **Much larger simulation budgets (`1,000`, `3,000`, and single-decision checks up to `30,000`):**
  - `1,000` simulations took 3× as long with no score gain.
  - `3,000` simulations (~10× the runtime) also failed to beat `300` across full careers.
  - On 32 sampled decision states, `3,000` and `30,000` simulations agreed on the best move 100% of the time, and `300` simulations already agreed with them roughly 96% of the time—only differing on close calls separated by a few tens of points. That confirms a one-step search has almost no extra juice to squeeze from more simulations.
- **Evaluating weights in NumPy (`float64`) instead of PyTorch (`float32`):** Roughly 40% faster per game (skipping PyTorch's per-call tensor overhead). Although the two agreed to within tiny fractions of a point on individual Q-values, occasional tie-breaks sent some careers down different paths, leaning mildly in NumPy's favor for no identified reason (the gap was small and not statistically clear). We shipped PyTorch in `mcts_dqn.py` for simpler code, while `mcts_selfplay.py` uses the NumPy path to keep thousands of self-play games fast.

## What was not explored

- **Multiple DQN checkpoints:** All tuning used the single default checkpoint; because DQN training seeds vary noticeably, we did not measure how much search gain depends on starting from a weaker or stronger checkpoint.
- **Sweeping prior temperature:** `50.0` was compared against a uniform prior, not swept across other temperatures.
- **Searching deeper through card placements:** Making a larger simulation budget worthwhile would require handling the 46,656 placement branch factor—for instance through progressive widening, grouping similar next-turn states, or pooling votes across many deep sampled-future trees. The self-play bot instead kept this one-decision search and improved the value network.
- **Whole-career runs above `3,000` simulations:** Larger budgets (`30,000` simulations) were tested only on individual decision states, not full careers.
