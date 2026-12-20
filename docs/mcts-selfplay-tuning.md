# Self-play value network tuning (stage 2)

Stage 2 of issue #37 trains a state-value network V(s) on the search's
own games and uses it in place of the DQN's value inside the stage 1
search (`bots/mcts_dqn.py`, `docs/mcts-dqn-tuning.md`). Several rounds
are played, each with the latest V.

**Result:** search with V beats search over the DQN by about +145
points (2%), and the gain levels off at around round 9. Nothing here is
shipped as a bot. The training code is in `experiments/stage2/`.

## How the search uses V

`HybridBot` in `selfplay.py` is the stage 1 search with one change:

- a decision state is worth score so far + V(s), where V predicts the
  score still to come;
- an unvisited action starts at score + V(s) + Q(s, a) − max Q(s), the
  DQN's ranking shifted to V's level;
- priors stay a softmax of the DQN's Q-values, temperature 50.

The two jobs are separate because training Q-values directly on search
games failed when only the chosen action had a target (see "One-round
trials"). V scores states, and the frozen DQN only ranks actions.

Without V the bot is the stage 1 search, and that is the baseline
everywhere below. Both networks run in NumPy float64, which makes
slightly different choices from the shipped Torch bot
(`docs/mcts-dqn-tuning.md`), so compare these numbers only with the
baselines here.

## Training settings

| Parameter | Value |
| --- | --- |
| Network | 115 inputs, two hidden layers of 64, one output |
| Starting weights | the DQN's hidden layers; the output layer is the mean of its action outputs |
| Self-play per round | 1,000 careers, 300 simulations per decision |
| Exploration | first 10 decisions sampled in proportion to root visits |
| Training data | the last 2 rounds, 10% of careers held out |
| Target | score gained over the next 8 decisions + V there, or the actual remaining score if the career ends sooner |
| Fitting per round | 3 inner rounds × 60 epochs, each against a frozen copy of V |
| Round 1 only | first fits actual remaining scores, 120 epochs |
| Optimizer | Adam, learning rate 3e-4, batch 256, best validation epoch kept |

These are the `loop.py` defaults. Only the target was compared with
alternatives, in the one-round trials. The rest were never swept.

## Results over 15 rounds

Two DQN checkpoints, one self-play run each: A is training seed 42, B is
seed 3795622483. Every player faced the same 800 fresh careers
(`leveloff_seeds.txt`). `±` is the standard error of the paired
per-seed differences.

Baselines: A scored 7119 and finished 689 of 800; B scored 7058 and
finished 731.

| Round | A vs baseline | Finished | B vs baseline | Finished | Average |
| --- | --- | --- | --- | --- | --- |
| 1 | +43 ± 16 | 712 | +45 ± 21 | 738 | +44 |
| 2 | +83 ± 13 | 724 | +108 ± 17 | 745 | +96 |
| 3 | +77 ± 14 | 729 | +103 ± 17 | 755 | +90 |
| 4 | +112 ± 13 | 741 | +124 ± 16 | 755 | +118 |
| 5 | +126 ± 13 | 742 | +94 ± 19 | 751 | +110 |
| 6 | +109 ± 14 | 731 | +125 ± 16 | 757 | +117 |
| 7 | +110 ± 16 | 734 | +119 ± 19 | 743 | +114 |
| 8 | +141 ± 13 | 728 | +125 ± 18 | 739 | +133 |
| 9 | +128 ± 14 | 744 | +159 ± 16 | 753 | +143 |
| 10 | +135 ± 14 | 747 | +154 ± 17 | 754 | +145 |
| 11 | +118 ± 14 | 729 | +167 ± 17 | 749 | +143 |
| 12 | +119 ± 14 | 735 | +165 ± 17 | 752 | +142 |
| 13 | +120 ± 16 | 743 | +166 ± 16 | 749 | +143 |
| 14 | +114 ± 14 | 732 | +150 ± 17 | 751 | +132 |
| 15 | +132 ± 13 | 729 | +166 ± 16 | 749 | +149 |

The gain is not only fewer race failures. Among careers that both round
10 and the baseline finished, round 10 scored +118 ± 13 higher for A and
+168 ± 16 for B.

### Where it levels off

Single rounds are noisy: two rounds of one run differ by about 340
points on a typical seed. Averaging blocks of five rounds removes much
of that. The rule, fixed before each extension was run: a block that
adds less than 20 points over the one before it, with the whole 95%
interval below 20, counts as levelled off.

| Block | A | B | Average |
| --- | --- | --- | --- |
| Rounds 1–5 vs baseline | +88 ± 11 | +95 ± 14 | +92 ± 9 |
| Rounds 6–10 vs baseline | +125 ± 11 | +137 ± 14 | +131 ± 9 |
| Rounds 11–15 vs baseline | +120 ± 11 | +163 ± 14 | +142 ± 9 |
| Rounds 6–10 minus 1–5 | +36 ± 7 | +42 ± 9 | +39 ± 5.5 |
| **Rounds 11–15 minus 6–10** | **−4 ± 7** | **+26 ± 8** | **+11 ± 5** |

By that rule A has levelled off and B has not, and the average just
misses: its interval is +0.8 to +21.4. The reading that it has levelled
off rests on checks made after seeing the data:

- The average trend was +15 ± 2.5 points per round over rounds 1–5,
  +8 ± 2.4 over rounds 6–10, and +0.3 ± 2.4 over rounds 11–15.
- B reached +159 by round 9 and stayed there. Its block gain comes
  mostly from weaker rounds 6–8.

Growth of a few points per round can't be ruled out.

### Earlier checks on 400 seeds

Before the runs were extended, rounds 1–5 were scored on the 400 seeds
in `eval_seeds.txt`. A's round 4 was then replayed on 400 fresh seeds,
because it had been picked as the highest.

| Comparison | A, `eval_seeds.txt` | A, fresh seeds | B, `eval_seeds.txt` |
| --- | --- | --- | --- |
| Round 1 vs baseline | +84 ± 22 | +48 ± 18 | +117 ± 23 |
| Round 4 vs baseline | +98 ± 23 | +113 ± 17 | +133 ± 23 |
| Round 4 minus round 1 | +14 ± 17 | +65 ± 18 | +16 ± 22 |

The last row is why the 800-seed block comparison was needed: 400 seeds
and single rounds could not settle whether later rounds helped.

## One-round trials

These came first, on another machine with its own seed 42 checkpoint:
500 search careers, scored against search over the DQN on 48 seeds.

| Network fitted | Diff vs search over DQN |
| --- | --- |
| Per-action Q, from the search's root values | +33 ± 57 |
| Per-action Q, from actual outcomes, chosen action only | −3933 ± 119 |
| Both targets | +47 ± 65 |
| V, from actual outcomes | +36 ± 53 |
| V, 3-step targets, 3 inner rounds | +11 ± 91 |
| **V, 8-step targets, 3 inner rounds (used)** | **+48 ± 52** |

- **The collapse:** with a target only for the chosen action, the other
  five Q-values drift, and the search trusts them.
- **The other rows are within noise of each other,** so the choice of
  8 steps is not well supported.
- **400-seed follow-up** of the chosen row: +47 ± 25.
- **What that V fixed:** the DQN overestimates the final score by about
  320 points early in a career and 140 in the last turns. V's lower
  error was almost all that offset removed; its ranking of states barely
  improved. Search with V picked the same move as search over the DQN
  about 90% of the time, against 95% for two runs of the latter with
  different search seeds.

## Caveats and not explored

- **Two checkpoints, one run each.** The standard errors cover career
  seeds, not training luck, so the gap between A and B has no
  established cause.
- **The cause of the plateau is unknown.** More careers per round, a
  longer buffer, and a wider network were not tried. Neither was a
  search that plans through placements; the current one looks only one
  decision ahead (`docs/mcts-dqn-tuning.md`).
- **The DQN's ranking never improves.** Priors and the starting value
  of unvisited actions come from the frozen DQN in every round.
- **Resumed runs.** Both runs were stopped and resumed after rounds 5
  and 10. Career seeds are unaffected, but fitting shuffles differ from
  those of one uninterrupted run.

## Reproducing

Train a checkpoint first with `uv run python -m umamusime.bots.dqn`
(seed 42). For another seed, call `dqn.train` with
`dataclasses.replace(dqn.CONFIG, seed=...)` and its own `checkpoint`
path. Retraining on another machine may give different weights, so
always compare against a baseline played with the same checkpoint.

```bash
# Smoke test, under a minute
uv run python experiments/stage2/loop.py --out runs/smoke --rounds 2 --careers 8 --sims 50 --eval-sims 50 --eval-count 16 --epochs 3 --first-epochs 3 --inner-rounds 2

# Train 15 rounds, then score them all on the 800 seeds
uv run python experiments/stage2/loop.py --out runs/a --checkpoint dqn_checkpoint.pt --rounds 15 --skip-eval
uv run python experiments/stage2/evaluate_rounds.py --out runs/leveloff --run runs/a=dqn_checkpoint.pt --rounds 15 --seeds experiments/stage2/leveloff_seeds.txt
```

Repeat `--run DIR=CHECKPOINT` to score several runs together. Without
`--seeds`, `evaluate_rounds.py` draws fresh ones. `loop.py` extends a
finished run with `--start-round K --rounds N`, and
`evaluate_rounds.py` skips players it has already scored.

On an 8-core Ryzen 7 5800X with 16 processes, a round took about 11.5
minutes of self-play and 1 minute of fitting, and scoring one player on
800 seeds took about 9.5 minutes. Outputs go in `runs/`, which is
git-ignored; self-play data is about 45 MB per 1,000 careers.

## Files

In `experiments/stage2/`:

- `selfplay.py`: V, the search that uses it, career recording, fitting.
- `loop.py`: the multi-round training loop.
- `evaluate_rounds.py`: scores every round on shared seeds and compares
  blocks.
- `eval_seeds.txt`: the 400 seeds `loop.py` scores each round on.
- `leveloff_seeds.txt`: the 800 seeds of the 15-round results.

Both seed files were drawn with `secrets.randbits(32)`.
