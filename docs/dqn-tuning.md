# DQN tuning

The DQN bot is OpenSpiel's PyTorch `DQN` with a small MLP. We never
changed the algorithm. We tuned what it sees, how long it explores,
how long it trains, and which weights we keep, so that the greedy
policy scores as high as it can within a 5-minute training budget.
The defaults live in `DQNConfig` in `src/umamusime/bots/dqn.py`, and
the features live in `src/umamusime/observer.py`.

## Shipped settings

| Parameter | Value |
| --- | --- |
| Training budget | 400 000 agent steps |
| Exploration | linear 1.0 → 0.05 over the first 30% of steps |
| Snapshot selection | after epsilon reaches its floor, score 50 held-out careers every 20 000 steps and keep the best weights |
| Replay buffer | 100 000 |
| Network | MLP `[64, 64]`, ReLU |
| Optimizer / loss | Adam, `lr=0.01`, MSE |
| Discount | 1.0 |
| Batch / `learn_every` | 128 / 10 |
| Target sync | every 250 steps |
| Min buffer to learn | 1000 |
| Observation | 115 floats |
| Default training seed | 42 |

An agent step is one `DQN.step` call, including the terminal step of
each episode. Training takes about 4 minutes on the machine we tuned
on.

## How we tuned

Two sources of noise make DQN tuning easy to get wrong.

- **Training seeds.** Two runs of the same config with different
  seeds can differ by several hundred points.
- **Careers.** One career's score varies by about as much again.

A single `compare.py` run, which plays three careers from one
checkpoint, can't tell two configs apart.

So we trained every candidate from scratch on several training seeds
and scored each run greedily on a shared block of 200 careers. The
careers came from `base.play` and `split_rngs`, so every config faced
the same races and rolls. We compared each candidate with the
reference run on the same training seed and measured the mean of
those differences against their standard error.

A candidate had to clear two bars:

- **Screening:** gain more than twice that standard error on four
  screening seeds (six in later rounds).
- **Confirmation:** keep the sign on a fresh set of seeds and a fresh
  block of careers.

Each round changed one thing at a time on top of what had been
adopted so far. Training seeds were drawn with `secrets.randbits(32)`,
and none was used twice. Sweeps ran up to three processes with one
Torch thread each.

We also watched two things besides the mean:

- **Finished careers:** careers that didn't fail a race.
- **Early deaths:** race fails on turn 33 or earlier, through the
  Japanese Derby.

A config can raise its mean by finishing more careers or only by
failing later. Early deaths are the sign of a policy that has fallen
apart.

The sweep harness and its logs are not in the repository. They are
under `/opt/cursor/artifacts/tuning/dqn/`.

## Observation

The original observation had 55 floats: turn, the five stats, skill
points, energy, facility levels, and for each card a placement
one-hot and friendship. Everything that decides a career was in
there, but only indirectly:

- **Race gates.** The agent had to infer them from `turn / 78`. That
  includes the 815-stamina Tenno Sho (Spring) that has to be planned
  for from the first year.
- **Training outcomes.** The agent had to rebuild what each training
  would do from the card one-hots.

We appended features that state these outcomes directly:

- **Race features (4):** turns until the next race, speed and stamina
  margin against it, and stamina margin against the hardest remaining
  race. All are zero once no race remains.
- **Training features (5 × 9):** for each training, this turn's six
  stat gains, fail probability, energy change, and the share of cards
  attending.
- **Rainbow features:** one rainbow bit per card, and for each
  training the share of attending cards that are rainbowed on their
  own specialty.

These come from `UmaState.training_gains`, `failure_probability`,
`energy_delta`, `attending`, and `is_rainbow`. MCTS does not read
observations.

On their own, the new features and the exploration fix below each
helped a little. Together, they turned a policy that failed every
career into one that finished most of them.

We tried several more features, and none paid for itself:

- **Next-race extras:** margins against the second-next race, and
  summer-camp and finale flags.
- **Pace features:** the largest upcoming stat deficit divided by the
  decision turns left. These moved failures toward the Japan Cup
  instead of removing them.

We also left out a speed margin against the hardest remaining speed
gate. URA Finale Finals is both the last race and the highest speed
gate, so that margin is speed minus a constant, and speed is already
in the observation.

## Exploration

OpenSpiel's default `exp` epsilon schedule never gets below
`end + (1 - end) / e`, about 0.4 with our floor. So the agent made
random moves about 40% of the time for the whole run, and its replay
buffer filled with low-energy failures. We switched to the linear schedule.

The next problem was the unit of the budget. We used to budget
training in episodes and derive the decay length from 78 steps per
episode, but a career takes fewer agent steps than that: race turns
are not decisions, and a race fail ends the career early. Runs ran
out of episodes with epsilon still around 0.3, so the policy never
trained near-greedy, and late-career states were rare in its buffer.

Budgeting in agent steps fixes this, because the schedule then
reaches its floor on time. We tried decaying over 30%, 50%, and 70%
of the budget, to floors of 0.05 and 0.02.

- **Adopted: 30% to 0.05.** It scored highest and was higher on every
  screening seed.
- **Floors of 0.02 and 0.20:** no better.
- **Floor of 0.10:** the closest call. It beat the previous DQN both
  on its own and with snapshot selection. But with snapshot selection
  it lost to 0.05 on every confirmation seed, and it finished fewer
  careers.

## Budget and replay buffer

With exploration fixed, we spent the rest of the 5-minute budget on
training steps. We swept 275 000, 400 000, and 475 000 steps against
buffers of 50 000, 100 000, and 200 000.

- **Adopted: 400 000 steps with a 100 000 buffer.** It cleared
  screening on every seed and held its sign on confirmation, while
  staying near 4 minutes.
- **475 000 steps:** scored no higher. With a 200 000 buffer it also
  went past 5 minutes.
- **200 000-step buffer:** looked good at screening but collapsed on
  one confirmation seed.

## What we kept at OpenSpiel's or the original values

These changes cost time or stability without a reliable gain:

| Change tried | Result |
| --- | --- |
| Lower learning rate, Huber loss, `gamma` below 1 (early probes) | All hurt. The episode reward is the career score, so there is no reason to discount it. |
| Rewards scaled by 0.01 or 0.001, with the learning rate lowered to match | No setting beat unscaled rewards at `lr=0.01`. |
| Huber loss on scaled rewards | Most careers failed. |
| Gradient clipping at 10 | Did not help. |
| `learn_every` 4 or 5 | 20–40% slower, which pushed the run past 5 minutes, and no better. |
| Wider (`[128, 128]`, `[256]`) or narrower (`[32, 32]`) networks | No better. `[64, 64]` is enough once the features state the outcomes directly. |
| Batch 256 | Closest near miss: the gain fell just short of twice its standard error. |
| Target sync every 1000 steps | Worse than 250. 250 is the one cadence change from the original values that held up on fresh seeds. |

## Collapse and snapshot selection

Training for a long time at the epsilon floor has one failure mode:
the greedy policy sometimes falls apart late in training. Without
snapshot selection, one of the fourteen runs of the adopted schedule
ended at a mean of 3668. The other runs scored between about 6200
and 7000. The collapsed run had 59 early deaths in 200 careers. The
same pattern, one seed far below the rest, also showed up under
nearby schedules and buffer sizes. So it is a property of training
at the floor, not of one config.

Snapshot selection guards against it:

- **When:** once epsilon reaches its floor, every 20 000 steps.
- **What:** the training loop scores the greedy policy on 50 held-out
  careers.
- **Which weights:** at the end, it loads the best-scoring weights
  into both the Q network and the target network. The first strictly
  best score wins a tie.
- **Held-out careers:** they come from a separate `SeedSequence`
  child of the training seed, so they never overlap the evaluation
  careers.

On the collapsed seed, the snapshot came from before the collapse and
scored in line with the other seeds. Across twelve fresh training
seeds with snapshot selection, the per-seed means fell between 6790
and 6950, with 2 early deaths in 1200 careers on each block. The
restored step is usually between 260 000 and 380 000. Sometimes it is
the final weights, which is why selection runs to the end of the
budget instead of stopping early.

The 50 held-out careers cost some of the budget, but they are the
reason the policy is reliable from one training seed to the next.

## Evaluation and the training stream

Training draws on two kinds of randomness:

- **Career rolls** come from the environment's seeded stream.
- **Exploration and replay sampling** come from NumPy's global
  generator.

Evaluation must not touch either, or watching training would change
it.

- **Before:** `DQNBot.predict()` went through OpenSpiel's
  `act_epsilon_greedy`, which draws from the global generator even
  at epsilon 0. So every snapshot evaluation, and the old verbose
  progress log, shifted the training stream.
- **Now:** `predict()` reads the Q network directly and takes the
  best legal action. That is the same choice as before, without the
  draw.

The tuning runs above predate that change, so rerunning them today
follows a different training path and does not reproduce their exact
numbers. A matched pair on seed 42 trained in the same time, and the
two runs scored within a few points of each other on 300 careers.

## Where it stands

- **Remaining failures are late races.** URA Finale Finals, the Arima
  Kinen, the Japan Cup, and the Finale Semifinal, with the Tenno Sho
  (Spring) behind them. The policy no longer dies early.
- **Training seeds now agree closely.** Most of the remaining spread
  is from career to career: a single greedy career still varies by
  several hundred points.
- **Read `compare.py` with care.** Its three careers show what the
  bot does, not how good it is.
