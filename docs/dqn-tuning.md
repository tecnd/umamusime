# DQN tuning

## How it works

A Deep Q-Network (DQN) learns a gut feeling for the game during an upfront practice phase, then plays real careers purely on instinct—without looking ahead turn by turn.

At the center of the bot is a small neural network. On any decision turn, you hand it a numerical snapshot of the current career: your stats, energy, facility levels, upcoming races, where your support cards showed up, and what each training would produce right now. In return, the network outputs one number for each legal move (resting, or training speed, stamina, power, guts, or wit). That number—called a **Q-value**—is its prediction of how many *more* points you will earn over the rest of the career if you take that move now and play well afterward. During an actual game, the bot simply picks the move with the highest prediction.

The network learns those predictions by playing thousands of practice careers:

1. **Explore, then trust its instincts.** Early in training the network knows nothing, so it mostly picks random moves to see what happens. Over time it dials back the randomness and starts following its own best guesses most of the time (while still taking an occasional random move to avoid getting stuck in a rut).
2. **Remember and replay.** Every turn it plays is saved in a rolling memory called a **replay buffer**: what the career looked like, which move it picked, how many points it gained, and what the next turn looked like. Every few turns, it pulls a random batch of past moments from this memory to learn from. Replaying shuffled moments breaks up the strong correlation between consecutive turns and lets it learn from both good and bad experiences.
3. **Nudge predictions toward reality.** For each replayed moment, the network adjusts its weights so its prediction matches the points earned on that turn *plus* the best predicted remaining score on the next turn. To keep the network from chasing a moving target, that next-turn estimate comes from a slower-moving copy of itself (the **target network**) that only gets updated periodically.

```mermaid
flowchart TD
    subgraph Training["Practice phase (learning instincts)"]
        direction TD
        A["Observe current career state"] --> B["Pick a move (random early, mostly best guess later)"]
        B --> C["Play turn and save experience in replay buffer"]
        C --> D["Sample a random batch of past experiences"]
        D --> E["Adjust Q-network toward turn points + target network's next-turn estimate"]
        E --> F["Periodically copy weights to target network"]
        F --> A
    end

    subgraph Playing["Playing a real career"]
        direction TD
        P1["Observe current career state"] --> P2["Ask trained Q-network to score each legal move"]
        P2 --> P3["Play the highest-scoring move"]
    end
```

We use OpenSpiel's standard PyTorch `DQN` without modifying the algorithm itself. Tuning focused on what information the network gets to see, how long and how randomly it explores, how we spend a 5-minute training budget, and how we prevent late-training regressions.

## Our parameters and why we chose them

Defaults live in `DQNConfig` in `src/umamusime/bots/dqn.py`, and the input features live in `src/umamusime/observer.py`.

Because both random training seeds and individual career luck swing scores by hundreds of points, we never tuned from a handful of games. Every candidate setting was trained from scratch on multiple fresh seeds, tested greedily on a large shared set of paired careers (using separate career and bot RNGs via `split_rngs` so every candidate faced the exact same card placements and fail rolls), and required to beat the baseline convincingly on screening seeds and hold up on fresh confirmation seeds. Alongside average score, we watched how many careers finished without failing a race and how many died early (through the Japanese Derby), since early deaths are the clearest sign of a broken policy.

### What the network sees (`115` floats)

The original observation gave the network 55 numbers: turn progress, the five stats, skill points, energy, the five facility levels, and for each of the six support cards, where it showed up and its friendship level. Everything needed to play well was technically present, but hidden behind arithmetic—the network had to infer upcoming race requirements from the turn number alone (including steep stamina gates like Tenno Sho (Spring), which require planning from Year 1) and mentally compute what each training would yield from card placements.

We appended 60 derived features that spell those consequences out directly:

- **Upcoming race margins (`4`):** turns until the next race, current speed and stamina margin against it, and stamina margin against the hardest remaining race (all zero once no races remain).
- **This turn's training previews (`5 × 9 = 45`):** for each of the five training facilities, the six stat gains it would grant right now, its failure probability, its energy change, and the fraction of support cards attending.
- **Rainbow status (`11`):** one flag per card indicating whether it has reached rainbow friendship, plus per training facility the fraction of attending cards that are rainbowed on their own specialty.

On their own, these extra features and the exploration fix below each helped only modestly. Together, they turned a bot that failed nearly every career into one that finishes most of them.

### Exploration (`linear` decay from `1.0` to `0.05` over the first `30%` of steps)

Two defaults were quietly holding training back:

- **Schedule shape:** OpenSpiel's default exponential decay formula never drops below roughly 40% random moves with our floor. The bot spent the entire training run stumbling into low-energy training failures and filling its replay buffer with ruined careers. Switching to a linear schedule lets randomness actually fall to the floor.
- **Budget unit:** We originally budgeted training in *episodes* (careers) and derived the decay length assuming 78 decisions per career. In practice a career has fewer decisions—race turns aren't decisions, and failed races end careers early—so runs finished with randomness still hovering around 30%, starving the buffer of late-career states. Budgeting in **agent steps** (one `DQN.step` call per decision plus the terminal step) ensures exploration reaches its floor on schedule.

Decaying linearly to a `5%` random floor over the first `30%` of steps consistently scored highest, leaving `70%` of the run to refine near-greedy play.

### Training budget (`400,000` steps) and replay buffer (`100,000`)

This pairing consistently beat smaller budgets and stays comfortably inside our 5-minute training target (around 4 minutes on the tuning machine). A `100,000`-step buffer holds enough variety to stabilize learning without keeping overly stale early-exploration moves around.

### Snapshot selection (`50` held-out careers every `20,000` steps after reaching the exploration floor)

Training for a long stretch at a low exploration floor has a nasty failure mode: occasionally, the greedy policy suddenly collapses late in training. In one batch of 14 runs with the shipped schedule, a single seed fell apart—scoring roughly half as much as the others and suffering dozens of early race deaths—and the same occasional collapse showed up across neighboring schedules and buffer sizes.

Snapshot selection fixes this reliably:

- Once exploration reaches its floor, we evaluate the greedy policy every `20,000` steps on `50` held-out careers (seeded from a separate `SeedSequence` child of the training seed so they never overlap test careers).
- At the end of training, we restore whichever saved weights scored best into both the Q-network and the target network. We still train to the full budget rather than stopping early because the final weights are sometimes the winner.
- To keep these mid-training checks from perturbing training itself, `DQNBot.predict()` queries the Q-network directly rather than calling OpenSpiel's `act_epsilon_greedy(..., 0.0)`, which draws from NumPy's global random generator even at zero exploration.

With snapshot selection enabled, different training seeds now agree closely and almost never die early; most remaining score variation comes from career-to-career card luck, and remaining race failures happen in late-game races (URA Finale, Arima Kinen, Japan Cup, and occasionally Tenno Sho (Spring)).

### Network, optimizer, and update cadence

- **Network (`[64, 64]` MLP with ReLU):** Once the observation spells out training gains and race margins explicitly, a small two-layer network has plenty of capacity.
- **Discount (`1.0`):** The episode reward *is* the final career score, so points earned on turn 70 are worth just as much as points earned on turn 5. Discounting below `1.0` distorts that objective.
- **Optimizer and loss (`Adam`, `learning_rate = 0.01`, MSE loss, unscaled rewards):** Simple and strongest on our score scale.
- **Update cadence (`batch_size = 128`, `learn_every = 10`, `min_buffer_size_to_learn = 1000`, `update_target_network_every = 250`, default `seed = 42`):** Syncing the target network every `250` steps was the one cadence change from OpenSpiel's defaults that reliably held up on fresh seeds.

## What else we tried

- **Extra observation features:** Adding margins against the second-next race, summer-camp and finale flags, or "pace" features (largest upcoming stat deficit divided by remaining decision turns) did not pay for themselves—pace features shifted failures toward later races like the Japan Cup rather than preventing them. We also left out a separate margin against the hardest remaining *speed* gate because URA Finale Finals is both the last race and the highest speed gate, making it redundant with current speed.
- **Other exploration schedules and floors:** Decaying over `50%` or `70%` of steps was worse than `30%`. Floors of `0.02` and `0.20` were no better. A floor of `0.10` was the closest call—it improved over the pre-tuning baseline, but consistently lost to `0.05` once snapshot selection was active and finished fewer careers.
- **Other step budgets and buffer sizes:** `275,000` steps left performance on the table; `475,000` steps scored no higher and pushed past the 5-minute budget with a larger buffer. A `200,000`-step replay buffer looked good in screening but collapsed on confirmation.
- **Different network sizes:** Wider (`[128, 128]`, `[256]`) and narrower (`[32, 32]`) networks did not outperform `[64, 64]`.
- **Loss, discount, scaling, and gradient tweaks:** Discounting below `1.0`, lowering the learning rate, Huber loss, scaling rewards down (`0.01` or `0.001` with matching learning rates), and gradient clipping at `10` all either hurt or failed to beat unscaled MSE at `lr = 0.01`. Huber loss on scaled rewards caused most careers to fail.
- **Faster learning or larger batches:** Reducing `learn_every` to `4` or `5` slowed training by 20–40% (pushing past 5 minutes) with no gain. Increasing `batch_size` to `256` was our closest near miss, falling just short of our screening bar.
- **Slower target sync (`1000` steps):** Performed worse than `250`.

## What was not explored

- **Algorithm variants beyond vanilla DQN:** Double DQN, Dueling heads, Prioritized Experience Replay, or distributional value methods were not tried; we stayed within OpenSpiel's built-in `DQN`.
- **Joint hyperparameter sweeps:** Settings were tuned one lever at a time on top of previously adopted choices, so interactions (such as whether a wider network or batch size `256` helps more once snapshot selection is enabled) were not re-tested.
- **Longer training budgets or ensembling:** Budgets beyond ~5 minutes, or combining predictions from several independently trained checkpoints, were not explored.
