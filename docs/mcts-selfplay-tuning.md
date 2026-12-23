# MCTS self-play tuning

## How it works

In MCTS over DQN (`docs/mcts-dqn-tuning.md`), searching one step ahead using a pre-trained DQN neural network produces a stronger player than the DQN alone. That creates a natural opportunity: the DQN's value estimates were learned from its own weaker, noisier training games—and in fact systematically overestimate final career scores (by a few hundred points early in a career, tapering down near the end). What if we teach a new network to predict how well the *search bot itself* will score?

MCTS self-play does exactly that in repeating rounds, inspired by AlphaZero:

1. **Play self-play careers.** The search bot plays a batch of full careers using its current value network, adding a bit of deliberate variety in the opening turns so it doesn't replay the exact same career every time.
2. **Train a state-value network `V(s)`.** After the batch finishes, we train a dedicated neural network `V(s)` to predict how many *more* points the search bot will earn from each decision state it visited.
3. **Plug `V` back into the search and repeat.** A more accurate `V` helps the search make better choices, which produces stronger example careers for the next round.

```mermaid
flowchart TD
    subgraph Round["Repeating self-play rounds"]
        direction TD
        A["Play a batch of careers using search guided by current V and frozen DQN"] --> B["Record decision states and scores from those careers"]
        B --> C["Fit state-value network V to predict remaining score from each state"]
        C --> A
    end

    subgraph Search["Inside each search decision"]
        direction TD
        S1["Frozen DQN ranks moves (priors and unvisited offsets)"] --> S3["Run PUCT search over real chance outcomes"]
        S2["Trained V scores each reached state (points so far + V)"] --> S3
        S3 --> S4["Play the most-visited move"]
    end
```

### Why we separate state value (`V`) from move ranking (`Q`)

During search, two different jobs happen at each node: judging how good a position is overall, and ranking which moves look most promising to check first. Here, we split those two jobs across two networks:

- **`V(s)` (trained by self-play)** scores positions: a decision state is worth `score so far + V(s)`.
- **The frozen DQN (`Q`)** only supplies the relative ranking of moves—setting the search priors and giving unvisited actions a starting offset (`score + V(s) + Q(s, a) − max Q(s)`).

We split them because in a self-play career, the bot only executes *one* action per turn, so we only observe what happened after that one move. When we tried updating all six per-action Q-values from self-play outcomes, the five unchosen actions had no fresh targets, drifted into nonsense, and caused the search to collapse completely. Keeping `V` separate from the frozen DQN avoids that trap.

Overall, self-play reliably beats MCTS over the DQN alone by roughly 2%—not just by failing fewer races, but also by scoring higher on careers that both bots finish. Gains accumulate over the first ~9 rounds and then level off.

## Our parameters and why we chose them

Defaults live in `SelfPlayConfig` in `src/umamusime/bots/mcts_selfplay.py`. Only the training target was compared against alternatives in early trials; the remaining settings were chosen as sensible defaults rather than swept.

- **Value network architecture and warm start (`115` inputs → `[64, 64]` ReLU → `1` output, scaled in thousands of points):** `ValueNetwork` copies the frozen DQN's hidden layers and initializes its single output head to the average of the DQN's action heads, so `V` starts with useful features rather than random noise. Because `V` is trained alongside one specific DQN's move rankings, `mcts_selfplay_checkpoint.pt` bundles both networks together.
- **Self-play rounds (`rounds = 15`, `careers_per_round = 1000`, `max_simulations = 300`):** Round 1 plays the plain MCTS-over-DQN search (since `V` is not fitted yet), and rounds 2–15 play with the latest `V`. Across two independent DQN checkpoints evaluated on 800 fresh careers (grouped into five-round blocks to average out single-round noise), gains climbed steadily through roughly round 9 and flattened out over rounds 11–15. The committed checkpoint is round 15 simply because it is the end of the run—not cherry-picked as a lucky peak. All 15 rounds take about 30 minutes on 4 cores, most of it spent fitting `V`; before careers were batched they took roughly 3 hours on an 8-core / 16-thread CPU.
- **Opening exploration (`explore_decisions = 10`):** For the first 10 decisions of each self-play career, the bot samples its move in proportion to root visit counts instead of always taking the single top move. This diversifies the dataset so `V` learns across varied early game states.
- **Sliding training window (`buffer_rounds = 2`, `10%` held out):** Each round trains on careers from the two most recent rounds—recent enough to match the current policy while large enough to smooth out noise—holding out 10% of whole careers for validation.
- **Bootstrapped training targets (`n_step = 8`, `inner_rounds = 3`, `epochs = 60`; Round 1 warm-up `first_epochs = 120`):** Rather than fitting purely to noisy final career scores, each training target is the actual score gained over the next `8` decisions plus a frozen copy of `V` at that future state (falling back to the actual remaining score if the career ends sooner). Each round performs 3 inner refits of 60 epochs against freshly frozen targets, keeping the epoch with the lowest validation error. Round 1 starts with a 120-epoch pass against actual remaining scores to anchor `V` before bootstrapping begins. In early diagnostics, most of `V`'s immediate error reduction came from removing the DQN's systematic overestimation rather than radically reordering states (search with `V` still agreed with MCTS over DQN on roughly 90% of moves).
- **Optimizer (`Adam`, `learning_rate = 3e-4`, `batch_size = 256`, default `seed = 20261218`):** Conservative supervised-learning defaults for stable regression.
- **Batched training careers (`_BatchSearch`, `_play_careers`):** Training plays 250 careers side by side on `BatchModel` (`src/umamusime/batch.py`) instead of running the bot 250 times. Every career is always at the same turn, and each still runs its own 300 simulations one after another. The one difference from the bot's search is that it keeps no tree: if a simulation meets a next turn it has already seen, it scores that turn again instead of looking one turn further. With 46,656 card layouts per turn, that is rare. On 280 saved states it picked the bot's action 97% of the time, the same as the bot agreeing with itself on a new seed. Over whole careers with exploration on, 4,000 batched careers averaged 7,145 ± 7 and 427 played by the bot 7,172 ± 17; careers that finished averaged 7,222 and 7,221. One career takes about 0.06 s on one thread instead of about 6 s. The batch size is part of the random stream, so changing it changes the careers a seed produces; the number of worker processes does not matter.
- **NumPy `float64` inference (`_NumpyMLP`):** Both `Q` and `V` run through a lightweight NumPy copy of their weights when the bot plays, to avoid PyTorch's per-call overhead. Because `float64` NumPy can occasionally break close search ties differently from `mcts_dqn.py`'s `float32` PyTorch path, always benchmark a new self-play checkpoint against the same DQN via `MCTSSelfPlayBot(q_network, None)`.

## What else we tried

In initial one-round trials (500 search careers per variant), we compared several ways of fitting a network to self-play data:

- **Per-action Q-values fitted to actual career outcomes (chosen action only):** Collapsed catastrophically, losing thousands of points because the five unchosen actions drifted without targets and misled the search.
- **Per-action Q-values fitted to the search's root values (or both root values and actual outcomes):** Avoided collapse, but showed no clear advantage over training a separate state-value network `V`, while carrying more risk of distorting move rankings.
- **`V` fitted purely to actual remaining career scores (Monte Carlo targets) or `3`-step targets:** Both worked and landed within noise of `8`-step targets. Because the one-round trials could not clearly separate them, `8`-step bootstrapping should be treated as a reasonable choice rather than a strongly proven optimum.

## Retraining with batched careers

The committed checkpoint was retrained in one uninterrupted 15-round run after self-play careers were batched, using the same DQN and default settings. It plays as well as the checkpoint it replaced, with no measurable difference (± is one standard error):

| | Previous | Retrained | Difference |
|---|---|---|---|
| The bot, 200 shared career seeds | 7,214 ± 35 | 7,228 ± 39 | +14 ± 43 |
| Batched careers without exploration, 4,000 each | 7,245 ± 6 | 7,255 ± 7 | +10 ± 9 |

It finished 186 of the 200 shared careers, against 184. The self-play means printed during training stayed between 7,099 and 7,181 from round 2 on. Those careers include exploration, so they are lower than the bot's.

The other comparisons in this document were measured with earlier checkpoints.

## What was not explored

- **Sweeping `SelfPlayConfig`:** Virtually every training knob—careers per round, buffer length, exploration turns, inner refit rounds, epochs, learning rate, batch size, and network width—was left at its initial setting, so the cause of the plateau around round 9 is unknown.
- **Improving move rankings (policy learning):** The priors and unvisited-action offsets come from the same frozen DQN in every round. Training a policy head from MCTS visit counts (as in full AlphaZero) was not tried.
- **Deeper search through card placements:** Self-play kept the one-decision look-ahead of MCTS over DQN (`docs/mcts-dqn-tuning.md`); pairing `V` with a deeper placement-aware search remains untested.
- **Multiple self-play runs per DQN, or cross-pairing networks:** We ran one 15-round self-play run on each of two DQN checkpoints, so we cannot separate checkpoint quality from self-play training luck, and pairing `V` with a different DQN was not tested.
- **Uninterrupted 15-round runs:** Both tuning runs were paused and resumed after rounds 5 and 10 (which slightly changes mini-batch shuffle order relative to a single uninterrupted run). The training code was also moved from experiment scripts into `mcts_selfplay.py` afterward, verified to reproduce careers and weights on a short multi-round check. The committed checkpoint comes from a later, uninterrupted run with batched careers (see below).
