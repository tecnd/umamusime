# MCTS over DQN tuning

`bots/mcts_dqn.py` is stage 1 of an AlphaZero-style bot (issue #37):
a PUCT search whose priors and leaf values come from the trained DQN
checkpoint. Nothing trains the network here. Stage 2
(`bots/mcts_selfplay.py`, `docs/mcts-selfplay-tuning.md`) trains a value
network on the search's own games and scores about 145 points higher.

## Shipped settings

| Parameter | Value |
| --- | --- |
| Network | `dqn_checkpoint.pt`, frozen |
| Leaf value | score so far + best legal Q-value |
| Value of an unvisited action | score so far + its Q-value |
| Prior | softmax of legal Q-values, temperature 50 points |
| Selection | PUCT, `uct_c` = 1000 score points |
| `max_simulations` | 300 |
| Chance during search | real chance outcomes, sampled (no sampled futures) |
| Final choice | most visits, then the higher value |

A game takes about 7.5 s with all four cores busy.

## How the search works

DQN trains on per-turn rewards with discount 1.0, so Q(s, a)
estimates the score still to come after taking a in s. The score so
far plus the best legal Q-value is an estimate of the whole career's
score, on the same scale as `returns()`. The search uses that estimate
everywhere MCTS would use a rollout.

Each simulation picks an action at the root by PUCT, applies it,
samples chance outcomes until the next decision or the end of the
career, and scores that state with the network. A distinct sequence of
chance outcomes gets its own child node, and a revisited child is
searched in turn.

The tree is its own small search, not OpenSpiel's `MCTSBot`.
`MCTSBot`'s PUCT values an unvisited child at 0. Visited children are
valued near the career score, thousands of points, so the first child
`MCTSBot` tried kept every later visit. With Q-softmax priors that is
always the network's greedy action. On 12 smoke seeds the
`MCTSBot`-based version played every decision as greedy DQN did and
scored exactly the same. Here an unvisited action starts at the
network's estimate for it, score so far plus Q(s, a).

## What the search actually does

This is a one-decision look-ahead. Between two decisions lie an
optional fail/success roll and six placement chance nodes
(6^6 = 46,656 placement combinations), so almost every simulation
reaches a next-turn state the tree has not seen. At four saved states,
300 simulations made 298 to 300 distinct next-turn nodes and revisited
at most two of them, once.

So each root action's value is the average of "score next turn + best
Q next turn" over about as many sampled next turns as it got visits.
That is a one-step Bellman backup through the real chance outcomes,
replacing the network's direct estimate Q(s, a). The gain over greedy
DQN comes from that correction, not from deep planning.

Searching on one sampled placement future per decision, as
`mcts_sampled_futures.py` does, removes the placement nodes and lets
the tree go deeper. It was no better here and slower. The network's
value already looks ahead, and a single future makes the search plan
as if it knew placements it cannot know.

## Results

Every row is the same `dqn_checkpoint.pt` (the default training seed,
42, trained in 284 s), scored on paired career seeds through
`base.play` and `split_rngs`, so both bots faced the same races and
rolls. `±` is the standard error of the per-seed differences.

The 48 paired seeds of `docs/mcts-tuning.md`. Greedy DQN on them:
mean 6787, passed Kikuka Sho 48/48, finished 42.

| Setting | Mean | Diff vs DQN | Higher / lower | Finished | Time |
| --- | --- | --- | --- | --- | --- |
| sampled futures, `uct_c` 200 | 7012 | +225 ± 111 | 33 / 15 | 41 | 8.2 s |
| sampled futures, `uct_c` 1000 | 7046 | +259 ± 98 | 39 / 9 | 44 | 7.5 s |
| sampled futures, `uct_c` 1000, uniform prior | 6954 | +167 ± 94 | 30 / 18 | 40 | 6.3 s |
| `uct_c` 300 | 7086 | +300 ± 73 | 38 / 10 | 44 | 5.3 s |
| **`uct_c` 1000 (shipped)** | **7073** | **+286 ± 72** | **31 / 17** | **45** | **5.4 s** |
| `uct_c` 3000 | 6990 | +203 ± 85 | 32 / 16 | 42 | 5.2 s |
| `uct_c` 1000, 1000 simulations | 7075 | +288 ± 75 | 35 / 13 | 40 | 17.3 s |

Rows without "sampled futures" search on real chance outcomes. Settings
from `uct_c` 300 to 1000 are within noise of each other, and so is
1000 simulations, at three times the cost. The shipped row was chosen
before the confirmation run.

Confirmation on 48 fresh seeds (below), shipped settings against
greedy DQN: 7116 against 6690, **+426 ± 131**, higher on 35 and lower
on 13. Every search career finished; greedy DQN finished 40 and died at
Kikuka Sho once.

### NumPy and Torch evaluation

The rows above evaluated the network with a NumPy copy of its weights
in float64. The shipped bot calls the Torch network directly, in
float32, for simpler code. The two agree to within 0.0013 points on
1,285 decision states and never pick a different best action, but the
rounding still tips some close search choices, after which a career
plays out differently. Re-measured with Torch:

| Seeds | Greedy DQN | Torch | Diff vs DQN | Torch minus NumPy | Finished | Time |
| --- | --- | --- | --- | --- | --- | --- |
| 48 tuning seeds | 6787 | 7041 | +254 ± 74 | −32 ± 19 (5 / 12) | 45 | 7.7 s |
| 48 fresh seeds | 6690 | 7063 | +373 ± 132 | −53 ± 31 (3 / 15) | 48 | 7.5 s |

Each Torch-minus-NumPy gap is under two standard errors, but both
lean the same way: of the 35 careers that diverged, NumPy scored
higher on 27. No cause was found. Torch also costs about 40% more
time per game: about 45 µs more per network call, mostly building the
tensor and Torch's per-call overhead, not the forward pass.

For scale, `docs/mcts-sampled-futures-tuning.md` puts the
sampled-futures MCTS bot at about 6170 on the first 48 seeds, at about
50 s per game.

## Larger budgets

More simulations do not help this search. A minute per decision would
be about 150,000 simulations, 500 times the shipped budget; 48 careers
at that rate would take about 13 hours on four cores, so it was
measured in two smaller steps, both with Torch evaluation.

**Careers at 3,000 simulations (10×)** on the 48 tuning seeds: mean
7027 against 7041 at 300, **−14 ± 65** (higher on 23, lower on 25),
+241 ± 75 over greedy DQN, 44 finished. About 68 s per game with
three processes.

**Single decisions at up to 30,000 simulations (100×).** States came
from shipped-bot careers on the first four tuning seeds, every eighth
decision from decision 4: 32 states. Each was searched 5 times at 300
simulations, 3 times at 3,000, and once at 30,000 (about 10 s), with
different search seeds.

- 3,000 and 30,000 chose the same action at all 32 states.
- 300 chose differently in 7 of 160 searches, at 3 of the states.
- At those 3 states, the 30,000-simulation values put the action that
  300 sometimes chose 6, 11, and 41 points below the best. Across all
  32 states, the gap between the best and second-best action at
  30,000 simulations had a median of 57 points.

About 4% of decisions changing by tens of points is roughly 50 points
over a 66-decision career, below the noise of a 48-seed comparison.
That matches the career result.

The reason is the one in "What the search actually does": the search
almost never revisits a next-turn state, so it cannot plan more than
one decision ahead. Extra simulations only average more sampled next
turns for each root action, and 3,000 already pins those averages
down. A larger budget would need a search that goes deeper through
placements (grouping similar next-turn states, or many deep searches
on sampled futures that vote) or a better value network to be worth
spending.

## Caveats and not explored

- One checkpoint. DQN training seeds differ by several hundred points
  (`docs/dqn-tuning.md`). The gain over a weaker or stronger
  checkpoint was not measured.
- The prior temperature (50) was not swept beyond comparing it with a
  uniform prior.
- A deeper tree needs the placement nodes handled: progressive
  widening, or values that average over placements. Stage 2
  (`docs/mcts-selfplay-tuning.md`) kept this one-decision search and
  improved its value instead.
- Budgets above 3,000 simulations were checked only on single
  decisions, not on whole careers.

## Reproducing a game

```python
bot = mcts_dqn.load_bot(random_state=split_rngs(seed).bot_rng)
result = base.play(bot, seed=seed)
```

`mcts_dqn` and `base` are `umamusime.bots`, and `split_rngs` is
`umamusime.rng.split_rngs`. Sweeps ran four processes with one Torch
thread each. Seeds were drawn with `secrets.randbits(32)`.

The 48 fresh confirmation seeds:

1286036748, 51959446, 1526592294, 3508003951, 297003772, 427873872,
4164782774, 4205737707, 2020226685, 3971100487, 3384344512, 1736860007,
2901015884, 2911603643, 879794330, 4082704644, 2949877208, 3533789984,
1479209142, 1195996148, 2342645359, 2139867938, 3458618834, 3171728035,
2008540096, 1464431100, 3070421159, 2168202326, 155015381, 2217927540,
2195154056, 4089690803, 2453011015, 1331688292, 2920274346, 2560070541,
427236296, 3724954498, 480360851, 2662512241, 245854832, 4278096288,
1571837028, 1412579404, 2236654311, 2737667901, 1964647556, 1956855428.
