# Exact DP tuning

## How it works

Every MCTS bot in this repository runs into the same wall: between two training decisions, six support cards land independently in 6^6 = 46,656 possible layouts, so sampling a few hundred simulations barely scratches the surface. **Exact DP** (dynamic programming) skips sampling altogether and averages over *every single one* of those 46,656 layouts with exact probabilities, in a few milliseconds.

Three properties of Umamusime's rules make that possible:

1. **Card placements don't depend on history.** Placements are rolled fresh every turn, regardless of what happened earlier in the career. That means we can ask how many remaining points a career is worth *at the start of a turn*, before the cards even land. Call that start-of-turn value `V`.
2. **A training only cares about the cards standing on *that* facility.** Where the other cards wandered off to makes no difference to your stat gains. With 5 training facilities and 6 cards (each either present or absent, giving 2^6 = 64 possible groups), there are only `5 × 64 = 320` distinct successful trainings—plus resting and a handful of failure outcomes, or roughly 330 distinct results in total.
3. **Averaging over all 46,656 layouts is just a fast lookup.** Once those ~330 results are scored (points earned this turn plus `V` of the next decision turn), the best move for any of the 46,656 layouts is simply the highest of six numbers (rest or one of the five trainings). Weighting each layout's best move by its exact probability gives the exact expected value of the turn.

```mermaid
flowchart TD
    A["Career at the start of a turn (cards not yet placed)"] --> B["Simulate all ~330 distinct results: rest, 320 trainings, and failures"]
    B --> C["Score each result: points gained + V of the next decision turn"]
    C --> D["For each of the 46,656 layouts, pick the highest-scoring move"]
    D --> E["Average across all layouts, weighted by exact probability"]
    E --> F["Exact expected value of this turn"]
```

The bot uses this exact calculation in two ways:

- **To play:** Once the real cards land on the current turn, the bot evaluates each legal move by weighing its exact success and failure outcomes, averaging exactly over all 46,656 layouts of the *next* turn, and only then asking `V` for the remaining turns. That gives a deterministic two-turn look-ahead with zero sampling—the bot always picks the exact same move for the same state, plays a full career in roughly half a second, and clearly outscores MCTS self-play and greedy DQN.
- **To train (working backwards from the end):** At the final training turn of a career, no training turns follow, so exact values need no neural network at all. Once we fit a small neural network `V` for that last turn, we use it to compute exact, noise-free target values for the turn before it, and walk backwards all the way to turn 0 (**backward induction**). One full backward pass over all decision turns is a **sweep**. Because a network is only accurate on careers like the ones it has seen, each sweep first plays fresh careers using the latest networks and refits on the states they reach.

```mermaid
flowchart TD
    A["Play careers with latest networks (random builds on sweep 1)"] --> B["Collect the career states visited at each turn"]
    B --> C["Last decision turn: compute exact values and fit its network"]
    C --> D["Previous turn: compute exact values using next turn's network, then fit"]
    D -->|repeat back to turn 0| D
    D --> E["Evaluate this sweep on fresh careers and keep the best"]
    E --> A
```

### What it optimizes

Career score, and nothing else. Because the URA Finale Finals happen *after* the last training turn, failing that final race costs zero score. The bot therefore does not spend trainings preparing for the Finals—nearly every career it fails to "finish" ends there rather than losing points to an earlier race gate. To reward finishing the Finals, a terminal bonus would need to be added in `exact_dp._continuation()`.

## Our parameters and why we chose them

Defaults live in `ExactDPConfig` and at the top of `src/umamusime/bots/exact_dp.py`. The vectorized turn rules live in `src/umamusime/batch.py`. Training takes roughly 25 minutes on 4 CPU cores.

- **Look-ahead (`LOOKAHEAD = 2`):** Looking two turns ahead instead of one gives a modest but real score improvement while still taking only milliseconds per turn. A third turn adds almost nothing while making every decision hundreds of times slower.
- **One network per decision turn (`44` inputs → `[128, 128]` ReLU → `1` output, scaled in thousands of points):** Neighboring turns can have very different value landscapes when a career race or summer camp sits between them, and separate networks fit backward induction cleanly because each turn's network is finished before the previous turn needs it. Width `128` had clearly lower fitting error than `64` for very little extra cost.
- **State features (`44` floats):** Current stats, their score values, energy, facility uses (capped at `16`, where facilities hit max level), and card friendships (capped at `80`, the rainbow threshold, plus rainbow flags). Skill points are omitted because they only add flat score and never affect future trainings or race gates. Distances to upcoming race gates are included at multiple scales alongside energy-threshold steps, because career value drops off a cliff at a failed race gate and failure rates bend at specific energy levels—those features cut fitting error most sharply right before races.
- **Ramping sweep schedule (`6 × 1,000` careers / `200` steps, `2 × 4,000` / `500`, `2 × 16,000` / `3,000`, keeping the best sweep across `20,000` greedy evaluation careers):** Early sweeps only need to discover what strong careers look like, so running huge early sweeps wastes time—a uniform schedule of 8,000-career sweeps took over four times as long to reach the same early progress. Saving the large sweeps for the end focuses compute on sharpening accuracy around good play.
- **Training career mix (`45%` nearly greedy with real race gates, `35%` noisier without race gates, `20%` random builds without race gates; sweep 1 uses `100%` random builds):** Ignoring race failures while collecting states for the noisy and random-build shares guarantees plenty of late-turn states from the very first sweep, while the exact target computation always enforces the real race gates.
- **Scattered synthetic states (`scattered = 0.2`):** Adds 20% extra made-up rows built by mixing values from different careers and perturbing stats and energy. That keeps `V` sensible on unusual hand-edited states entered into the sandbox—cutting error several-fold on synthetic states without hurting accuracy on real careers.
- **Optimizer, loss, and schedule (`Adam`, `OneCycleLR` peaking at `learning_rate = 1e-2`, `batch_size = 512`, Smooth L1 loss with `beta = 0.1`, default `seed = 20261222`):** Smooth L1 becomes linear past 100 points of error so doomed outlier careers don't dominate updates. Raising the peak learning rate from `2e-3` to `1e-2` and doubling final-sweep steps from `1,500` to `3,000` both reduced fitting error cleanly.
- **Half-precision (`float16`) checkpoint:** Shifts predicted values by less than a point while halving the committed checkpoint to around 3 MB.
- **Game fingerprinting:** A checkpoint is tied to one specific deck, race schedule, and set of rule constants. It stores a fingerprint of them, and `load_bot()` refuses to load for a different game; train a matching checkpoint for custom setups:

```python
from umamusime.bots import exact_dp

if __name__ == "__main__":  # training starts worker processes
    exact_dp.train(game=my_game, checkpoint=my_path)
    exact_dp.play(game=my_game, checkpoint=my_path)
```

## What else we tried

The architecture, activation, learning-rate, and batch-size trials below compared fitting error on representative turns rather than running full multi-sweep trainings.

- **Three-turn look-ahead (`LOOKAHEAD = 3`):** Took around 2 seconds per decision and almost never changed the chosen move, contributing negligible career score.
- **Equal-sized large sweeps (`8,000` careers per sweep):** Took over four times as long to reach what small 1,000-career early sweeps achieved.
- **Narrower (`[64, 64]`) and wider (`[256, 256]`) networks:** `64` had noticeably higher error. `256` edged out `128` slightly at the same learning rate, but took more than twice as long to fit—spending that compute on more gradient steps at width `128` was the better trade.
- **Other activations (`SiLU`, `Tanh`):** Worse than ReLU, especially right before race gates where value changes sharply.
- **Other learning rates (`2e-3`, `2e-2`) and fewer final steps (`1,500`):** Both alternative learning rates had higher error than `1e-2`, and `1,500` steps left accuracy on the table compared to `3,000`.
- **Other batch sizes (`256`, `1024`):** No better than `512` for the fitting time spent.

## What was not explored

- **More large sweeps:** The second 16,000-career sweep still improved slightly over the first (a third was started but stopped before finishing), so a small gain may remain.
- **Training-seed variance:** The shipped checkpoint comes from a single seed; we have not measured how much final strength varies from seed to seed.
- **Tuning the sweep schedule, career mix, or scattered ratio:** All three were chosen as sensible defaults rather than swept.
- **Whether a fundamentally different style of career exists:** Deeper look-ahead no longer changes choices, which shows `V` is consistent with the play it produces—but does not rule out a better strategy that the training sweeps never visited.
- **Rewarding a finished URA Finale Finals:** Adding a terminal bonus for passing the final race was not tested.
