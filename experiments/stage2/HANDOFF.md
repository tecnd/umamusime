# Stage 2 handoff: value network from search self-play

Issue #37 asks for an AlphaZero-style bot. Stage 1, search guided by the
frozen DQN, is in PR #43 (`src/umamusime/bots/mcts_dqn.py`,
`docs/mcts-dqn-tuning.md`). Stage 2 trains a value network on the search's
own games. This folder is the stage 2 experiment, packaged to run on a
machine with more cores. It is experiment code, not part of the package.

## The question

Does a value network trained on the search's own games, over several
rounds, make the search clearly stronger than search over the DQN? One
round on this 4-core machine gave a small, barely significant gain (below).
The loop here runs several rounds, each playing with the latest network.
The test is whether the gain grows past about +50 or levels off.

## What is known so far

All numbers are from one DQN checkpoint (default training seed 42).
"Search over DQN" is the PR #43 bot. `±` is the standard error of the
paired per-seed difference.

**Stage 1, search over DQN vs greedy DQN:** +254 ± 74 (48 tuning seeds)
and +373 ± 132 (48 fresh seeds), about 7.5 s per game.

**Stage 1 doesn't benefit from more compute.** 3,000 simulations scored
the same as 300 over 48 careers (−14 ± 65). At 32 saved states, 30,000
simulations picked the same move as 3,000 every time. The search is a
one-decision look-ahead: the six random placements per turn mean it
almost never revisits a next-turn state. Only a better value, or a search
that plans through placements, can help.

**The DQN's value is biased.** "score so far + max Q" against the actual
final score of search careers: it overestimates by about +320 early in a
career and still by +140 in the last turns.

**One round of stage 2** (500 search careers, 32,745 decisions, the first
10 decisions of each career sampled in proportion to root visits):

| Network fitted | Search score vs search over DQN, 48 seeds |
| --- | --- |
| Per-action Q ← search root values | +33 ± 57 |
| Per-action Q ← actual outcome, chosen action only | −3933 ± 119 (collapse) |
| Both targets | +47 ± 65 |
| V(s) ← actual outcome | +36 ± 53 |
| V(s) ← 3-step targets, 3 inner rounds | +11 ± 91 |
| V(s) ← 8-step targets, 3 inner rounds | +48 ± 52 |

- **Why the chosen-action variant collapsed:** the other five Q-values
  get no target and drift, and the search trusts them. That is why the
  design separates the jobs: V(s) scores states, and the DQN's Q only
  ranks actions.
- **What V actually fixed:** V's lower error against actual outcomes
  (about 560 against 630 points RMSE) is almost all the DQN's offset
  removed. Ranking accuracy barely changed.
- **How much V changes play:** search with V picks the same move as
  search over DQN about 90% of the time. Search over DQN agrees with
  itself 95% of the time across search seeds.

**400 paired seeds (`eval_seeds.txt`), 8-step V vs search over DQN:**
7166 against 7119, **+47 ± 25** (bootstrap 95% interval about +1 to +97).
Higher on 200 seeds, lower on 200, median difference +1. Finished
careers rose from 373 to 380, and Japan Cup deaths fell from 6 to 2.
Among careers both bots finished: +21 ± 21. So the gain, if real, comes
from avoiding race failures, not from scoring more in typical careers.

## How the bot uses V (`selfplay.py`)

`HybridBot` is the shipped search with one change in `_expand`:

- a decision state is worth `score + V(s)`, where V predicts the score
  still to come;
- an unvisited action starts at `score + V(s) + Q(s,a) − max Q(s)`, the
  DQN's ranking shifted to V's level;
- priors stay a softmax of the DQN's Q (temperature 50).

With no V it is the shipped search. Both networks run in NumPy float64
(about 5.3 s per career on one core at 300 simulations, against 7.5 s
for the shipped Torch call). The NumPy baseline makes slightly different
choices from the shipped Torch bot, because float32 rounding tips close
calls. Torch scored 32 and 53 points lower on the two 48-seed sets,
under two standard errors each. Compare rounds only against the
baseline that `loop.py` measures itself, never against PR #43's numbers.

## The loop (`loop.py`)

Each round:

1. **Self-play.** Play `--careers` careers with the current bot: round 1
   uses search over DQN, later rounds use search with the latest V.
   Record every decision: observation, score, action, root visits and
   values, and the score still to come. The first 10 decisions sample
   the action in proportion to visits.
2. **Fit V** on the last `--buffer-rounds` rounds of data, holding out
   10% of careers.
   - Round 1 first fits actual outcomes (`--first-epochs`), starting from
     the DQN's hidden layers.
   - Every round then runs `--inner-rounds` of n-step fitting, warm
     started. Target: the score gained over the next `--n` decisions
     plus V at that point, or the actual remaining score if the career
     ends sooner. Each inner round freezes a copy of V for its targets.
     The epoch with the lowest validation error is kept.
3. **Evaluate** search with the new V on the paired evaluation seeds
   (default: the 400 in `eval_seeds.txt`), against a baseline run once
   at the start (search over DQN, no V).

Defaults: 5 rounds, 1,000 careers per round, 300 simulations, n = 8,
3 inner rounds, 60 epochs (120 for round 1's outcome fit), lr 3e-4,
buffer of 2 rounds.

## Running it

```bash
git fetch origin claude/stage2-selfplay
git checkout claude/stage2-selfplay
uv sync
```

The DQN checkpoint isn't in git (`*.pt` stays uncommitted). Train it
with the default seed; it takes about 4 minutes:

```bash
uv run python -m umamusime.bots.dqn
```

A checkpoint trained on another machine may differ from the one used
above. That's fine: the loop measures its own baseline.

Smoke test, about a minute:

```bash
head -c 200 experiments/stage2/eval_seeds.txt > /tmp/smoke_eval.txt
uv run python experiments/stage2/loop.py --out runs/smoke --rounds 2 --careers 8 --sims 50 --eval-sims 50 --eval-seeds /tmp/smoke_eval.txt --epochs 3 --first-epochs 3 --inner-rounds 2
```

Full run:

```bash
uv run python experiments/stage2/loop.py --out runs/stage2 --procs "$(nproc)"
```

To keep it running after you disconnect, use `nohup … > runs/stage2.log 2>&1 &`
or tmux. `--out` must be a new directory for a fresh run. If a run is
restarted with the same `--out`, it reuses `eval_baseline.json` but starts
again at round 1.

## How long it takes

The default run plays 400 + 5 × (1,000 + 400) = 7,400 careers at about
5.3 core-seconds each, about 11 core-hours. Careers are independent and
scale with cores:

| Cores | Self-play and evaluation |
| --- | --- |
| 16 | ~45 min |
| 32 | ~25 min |
| 64 | ~12 min |

These are extrapolations from one-core timing on this machine; the
machine above had only 4 cores to test with.

Fitting runs in the main process on up to 8 Torch threads and doesn't
scale with `--procs`. With a 2-round buffer of 1,000-career rounds it
fits about 130,000 decisions, 3 inner rounds × 60 epochs. Expect several
minutes per round, possibly 10 or more. On a many-core machine that can
rival self-play. If it does, lower `--epochs` or `--inner-rounds`. A GPU
would only speed up fitting: the network is tiny and the search evaluates
one state at a time.

## Outputs (`--out`)

- `summary.jsonl`: one line per stage. Lines with `"stage": "eval"`
  carry `diff` and `se` (paired, against the baseline), `higher` /
  `lower`, `finished`, and timings.
- `eval_baseline.json`, `eval_rK.json`: per-seed score and ending.
- `data_rK.pkl`: that round's self-play careers, about 50 MB per
  1,000 careers.
- `vnet_rK.pt`: V's weights after round K. Load them with
  `selfplay.load_vnet`.

## Reading the results

With 400 seeds the standard error is about 25.

- **Promising:** `diff` rises across rounds, clearly past +50, and at
  least two to three standard errors above zero. Also check that more
  careers finish (race failures are where the one-round gain came from).
- **Flat:** `diff` stays around +50 or within noise. Then a better value
  isn't the bottleneck, and the next step is a search that plans through
  placements: group similar next-turn states, or run many deep searches
  on sampled futures and vote.
- **Confirm before you believe it.** Picking the best of several rounds
  on the same 400 seeds favours whichever got lucky. Confirm the chosen
  round on fresh seeds drawn with `secrets.randbits(32)`.

Knobs worth trying if the default looks promising but slow:
- **`--sims 100` for self-play.** Not measured; the budget test suggests
  the search settles quickly.
- **More careers per round, or a longer buffer.**
- **A different `--n`.** Only 3 and 8 were tried, in one round.

## Files

- `selfplay.py`: `VNet`, NumPy evaluation, `HybridBot`, career
  playing and recording, n-step fitting.
- `loop.py`: the multi-round driver.
- `eval_seeds.txt`: the 400 paired evaluation seeds, drawn with
  `secrets.randbits(32)`. They were used once already, for the 400-seed
  result above.
