# Exact DP tuning

## How it works

Every other search bot here treats card placements as a wall. Between two decisions the six support cards can land in 6^6 = 46,656 ways, so MCTS samples a few hundred of them and never sees the same one twice. This bot does not sample placements at all: it averages over every one of them exactly, in a few milliseconds.

Three facts about the rules make that possible:

1. **Placements are rolled fresh every turn.** They do not depend on the career so far, so a career can be valued at the *start* of a turn, before the cards land. That value, `V_t`, is the score still to come.
2. **A training only depends on the cards standing on it.** Five facilities times 2^6 possible groups of cards is just 320 different trainings, plus one rest and a handful of failures.
3. **The rest is a table lookup.** Once those ~330 results are valued, the best action for any of the 46,656 layouts is the largest of six numbers. Averaging that over all layouts, weighted by their probabilities, is exact.

```mermaid
flowchart TD
    A["Career at the start of a turn, cards not yet placed"] --> B["Play out all ~330 distinct results: rest, 320 trainings, failures"]
    B --> C["Value each result: points gained + V of the next decision turn"]
    C --> D["For each of the 46,656 layouts, take the best action"]
    D --> E["Average over layouts, weighted by probability"]
    E --> F["Exact value of this turn"]
```

This one calculation is used twice.

**To play.** The bot sees where the cards landed. For each action it looks at the success and the failure, values each by averaging exactly over all of *next* turn, and only then asks `V`. That is a two-turn look-ahead with no sampling, so the bot makes the same choice every time it sees the same state.

**To train.** The calculation says what `V_t` should be, given `V` for the next turn. Training starts at the last decision turn, where nothing comes after, and works backwards to turn 0. Each turn has its own small network, fitted to targets that contain no luck at all. One pass over all turns is a **sweep**. `V` is only reliable for careers like the ones it was fitted on, so each sweep first plays new careers with the latest networks and refits on those.

```mermaid
flowchart TD
    A["Play careers with the latest networks (random builds in sweep 1)"] --> B["Collect the states met at every turn"]
    B --> C["Last decision turn: compute exact values and fit its network"]
    C --> D["Turn before: compute exact values using the network just fitted, and fit"]
    D -->|"repeat back to turn 0"| D
    D --> E["Play fresh careers to measure this sweep; keep the best sweep"]
    E --> A
```

### What it optimizes

Career score, and nothing else. The URA Finale Finals come after the last training turn, so failing that race costs no score. The bot does not prepare for it, and most of the careers it does not "finish" end there. To make finishing count, a bonus for passing the last race would have to be added in `exact_dp._continuation()`.

## How well it plays

On 200 shared career seeds, none of them used in training or tuning, the shipped checkpoint averaged **7,551 ± 54** points. MCTS self-play averaged 7,247 ± 52 on the same seeds (with its earlier checkpoint; the current one plays at the same level), so the paired gain is **303 ± 56** (about 4%). Greedy DQN averaged 6,872 ± 118. All intervals are 95%.

A career takes about half a second, against about 11 seconds for MCTS self-play on the same machine. Only 1 career in 200 lost score to a failed race. About 11% failed a race in all, nearly always the Finals, which cost nothing.

## Our parameters and why we chose them

Defaults live in `ExactDPConfig` and at the top of `src/umamusime/bots/exact_dp.py`. The turn rules it plays out live in `src/umamusime/batch.py`.

- **Look-ahead (`LOOKAHEAD = 2`):** Going from one turn to two is worth roughly 20 points a career and still takes only milliseconds per decision. A third turn takes about two seconds per decision and almost never changes the choice: on 198 sampled states it was worth about 1 point per career.
- **One network per turn (`44` inputs → `[128, 128]` ReLU → `1`):** Neighboring turns can be very different, because a race or summer camp falls between them. Separate networks also make working backwards clean: each is finished before the turn before it needs it. Width 128 had clearly lower error than 64, for little extra time.
- **Inputs:** Stats, their score values, energy, facility uses, and friendship, each cut off where more stops mattering (friendship at 80, uses at 16). Skill points are left out, since they only add to the score. Distances to the upcoming race gates appear at several scales, because the value falls off a cliff at a gate; that and the energy steps cut the error most on the turns just before races.
- **Sweep schedule (six of `1000` careers, two of `4000`, two of `16,000`):** Early sweeps only have to discover what good careers look like, so making them large wastes time. A schedule of equal sweeps of 8,000 careers took over six minutes to reach what small sweeps reached in under a minute and a half. The large sweeps at the end make the values accurate.
- **Career mix (`45%` nearly greedy, `35%` noisy, `20%` random builds):** The noisy careers and random builds ignore failed races while collecting states, so late turns are covered from the first sweep. The targets always apply the real race rules.
- **Scattered rows (`scattered = 0.2`):** Extra rows that mix numbers from different careers, so that `V` holds up on states typed into the sandbox. They did not hurt accuracy on real careers, and cut the error on such made-up states by a factor of two to seven.
- **Fitting (`Adam`, one-cycle schedule peaking at `1e-2`, batch `512`, up to `3000` steps):** Raising the learning rate from `2e-3` to `1e-2` cut the error for free, and doubling the steps from `1500` to `3000` cut it again.
- **Saved in half precision:** It moves values by under a point and keeps the committed file near 3 MB.

Training takes about 25 minutes on 4 CPU cores.

### Decks, races, and rules

A checkpoint fits one deck, race schedule, and set of training numbers. It stores a fingerprint of them, and `load_bot()` refuses to load for anything else. To play a custom game, train for it:

```python
from umamusime.bots import exact_dp

if __name__ == "__main__":  # training starts worker processes
    exact_dp.train(game=my_game, checkpoint=my_path)
    exact_dp.play(game=my_game, checkpoint=my_path)
```

## What else we tried

These compared fitting error at a few fixed turns, not whole training runs.

- **Width `256`:** Slightly lower error than `128` at the same learning rate, for over twice the fitting time. More steps at width 128 were the better use of it.
- **SiLU and Tanh activations:** Worse than ReLU, especially just before races.
- **Learning rate `2e-2`:** Worse than `1e-2`.
- **Batch size `256` and `1024`:** No better than `512` for the time taken.

## What was not explored

- **More large sweeps:** The second of the two gained 14 points over the first, so a little may be left. A third was started but stopped before it finished.
- **Other training seeds:** The shipped checkpoint is a single run. A run with earlier settings ended about 15 points lower, but how much results vary by seed alone was not measured.
- **The sweep schedule, career mix, and scattered share:** Chosen as sensible defaults, not swept.
- **How much is left to gain:** Deeper look-ahead no longer helps, so the values are consistent with the play they lead to. That does not rule out a better style of career that training never found.
