# AGENTS.md

## Project

Umamusime is a Python 3.11/OpenSpiel implementation of a simplified, single-player Umamusume career. The project uses `uv` for Python, dependency, environment, and command management. `docs/rules.md` is the detailed gameplay specification; keep it synchronized with behavior changes. `docs/mcts-tuning.md` records how the shipped MCTS parameters were chosen, `docs/mcts-sampled-futures-tuning.md` does the same for the sampled-futures MCTS bot, `docs/mcts-dqn-tuning.md` for the MCTS-over-DQN bot, `docs/mcts-selfplay-tuning.md` for the MCTS self-play bot, and `docs/dqn-tuning.md` does the same for the DQN observation and hyperparameters.

## Setup and checks

```bash
uv sync
uv run ruff check src
uv run ty check
uv run pytest
uv run python -c "from umamusime.game import UmaGame; print(UmaGame().new_initial_state())"
```

Tests live in `tests/` and run with `uv run pytest`; the `Tests` GitHub workflow (`.github/workflows/tests.yml`) runs them on pushes to `master` and on pull requests. Coverage is minimal, so also run Ruff, ty, and a focused smoke command for changed behavior. `uv run python -m umamusime.compare` is the full Random/MCTS/sampled-futures MCTS/DQN/MCTS-over-DQN/MCTS self-play benchmark; it is slow and always retrains DQN, into a temporary file rather than the committed `dqn_checkpoint.pt`. The self-play bot uses its committed checkpoint there.

Useful entry points:

- `uv run umamusime` — interactive human game.
- `uv run umamusime-sandbox explain STATE.json --bots mcts,dqn [--seed N]` — run selected bots once on a hand-entered `StateSnapshot` JSON (`-` reads stdin) and print each choice with MCTS visits/values or DQN Q-values (`--json` prints the same result shape as the web API, values keyed by action name); `dqn` and `mcts_dqn` raise if `dqn_checkpoint.pt` is missing, and `mcts_selfplay` if `mcts_selfplay_checkpoint.pt` is. `uv run umamusime-sandbox dump --seed N --decision K` writes a seeded random-bot career's snapshot to start from.
- `uv run umamusime-web [--port 8000] [--checkpoint PATH]` — browser UI over the same sandbox core: edit the snapshot in a form (or paste the CLI's JSON), tick bots, and see choices with per-action metrics.
- Every bot module's `main()` (`uv run umamusime` and the `python -m umamusime.bots.*` commands below) takes `--seed N` and `--trace PATH`; the trace is one JSON line per decision (`decision`, `snapshot`, `action`, `action_name`, `values`), and each snapshot feeds straight into `umamusime-sandbox explain`.
- `uv run python -m umamusime.bots.random_bot` — random baseline.
- `uv run python -m umamusime.bots.mcts` — benchmark MCTS.
- `uv run python -m umamusime.bots.mcts_sampled_futures` — benchmark MCTS searched on one sampled placement future per decision.
- `uv run python -m umamusime.bots.mcts_dqn` — benchmark PUCT search over the frozen DQN checkpoint (Q-values as priors and leaf values), training the checkpoint first if missing.
- `uv run python -m umamusime.bots.mcts_selfplay` — the same search with states scored by a value network trained on its own games. It loads the committed `mcts_selfplay_checkpoint.pt`, which holds that network and the DQN it was trained with; if the file is missing it trains a new one, which takes about 3 hours on 16 threads.
- `uv run python -m umamusime.bots.dqn` — load or create a DQN checkpoint (about 4 minutes to train, under a 5-minute budget). Both checkpoints are committed. After changing the observation, network shape, or game rules, delete and retrain `dqn_checkpoint.pt`, then `mcts_selfplay_checkpoint.pt`, and commit the new files; after a size or shape change the old weights will not load.

## Code map

- `src/umamusime/game.py` registers `UmaGame` and defines OpenSpiel metadata/parameters.
- `src/umamusime/state.py` owns the turn-phase state machine, action application, rewards, and terminal conditions.
- `src/umamusime/training.py`, `cards.py`, `scoring.py`, and `calendar.py` hold game data and pure calculations.
- `src/umamusime/actions.py` defines shared action/stat indices; tuple ordering is `speed, stamina, power, guts, wit, skill_points`.
- `src/umamusime/observer.py` builds the normalized RL observation (115 floats, layout in `docs/dqn-tuning.md`).
- `src/umamusime/bots/base.py` defines the `Bot` protocol (`predict(state) -> Prediction`), `Prediction`, `Decision`, `PlayResult`, `advance_chance()`, the shared career runner `play()` (re-exported from `umamusime.bots`), and the `parse_play_args()`/`write_trace()` helpers for bot `main()`s. `play()` records every decision's snapshot and prediction in `PlayResult.decisions`; `PlayResult.actions` is derived from them.
- `src/umamusime/bots/` contains human, random, MCTS, sampled-futures MCTS, DQN, MCTS-over-DQN, and MCTS self-play players built on `base.play()`; `compare.py` benchmarks selected bots on paired career seeds.
- `src/umamusime/sandbox.py` is the sandbox CLI; `explain_bots()` and `format_reports()` are the reusable core. `src/umamusime/web.py` (FastAPI) serves `web_index.html` and a JSON API (`/api/meta`, `/api/state`, `/api/example`, `/api/explain`) over it.
- `docs/rules.md` is the gameplay specification; `docs/mcts-tuning.md`, `docs/mcts-sampled-futures-tuning.md`, `docs/mcts-dqn-tuning.md`, `docs/mcts-selfplay-tuning.md`, and `docs/dqn-tuning.md` explain the shipped MCTS, sampled-futures MCTS, MCTS-over-DQN, MCTS self-play, and DQN parameters.
- `typings/pyspiel.pyi` supplies local OpenSpiel types for ty and is excluded as project source.

## Conventions and pitfalls

- Preserve OpenSpiel's explicit phases: six support-placement chance nodes, one player decision, then an optional fail/success chance node.
- Pass the support deck and race schedule as `UmaGame(cards=..., races=...)` sequences of `SupportCard` and `CareerRace`. OpenSpiel's parameter map only accepts primitive values, so those objects stay off the registered specification. Custom decks and schedules do not survive OpenSpiel game-string, pickle, or `serialize_game_and_state` round trips, and an unpickled `UmaGame` is unusable; nothing in the project relies on those paths.
- Keep stat/action tuple indices aligned through the constants in `actions.py`; skill points are the sixth stat but have no facility or growth parameter.
- MCTS wraps the game in `_TerminalView` to pass OpenSpiel's terminal-reward check, and the game's per-turn reward model is required by DQN. MCTS over DQN relies on it too: with discount 1.0, score so far plus Q is a whole-career estimate. It runs its own PUCT tree because OpenSpiel's values unvisited children at 0. Reading `observation_tensor()` at a chance node raises, so evaluate only decision states.
- `UmaState.from_snapshot(game, StateSnapshot)` builds a DECISION-phase state from hand-entered values (turn, stats, energy, facility use counts, card friendship/placement) without running turn-start effects; the score is derived from the stats. `to_snapshot()` and `StateSnapshot.to_dict()/from_dict()` round-trip it through JSON. It makes no validity checks.
- `UmaState.with_future_placements(FuturePlacements)` returns a planning clone whose later turns take pre-rolled placements instead of placement chance nodes; only the sampled-futures MCTS bot uses it. Real careers never set it, so the six placement chance nodes per turn are unchanged. `FuturePlacements` is shared between clones by reference so deep copies stay cheap.
- Each bot module under `src/umamusime/bots/` should define two things: a class implementing the `Bot` protocol (`predict(state: UmaState) -> Prediction`, returning the chosen action as `.action` plus per-action metrics such as MCTS visits/values or DQN Q-values in `.values`) and a `play()` function that optionally accepts a `seed` and delegates running a career to `base.play()`. Its `main()` reads `--seed`/`--trace` with `base.parse_play_args()` and writes the trace with `base.write_trace()`.
- Seed NumPy/OpenSpiel paths when reproducibility matters. Split each play
  seed with `SeedSequence.spawn(2)` into separate career and bot/search
  `RandomState`s (`rng.split_rngs`) so decision randomness does not reshuffle
  placements or fail rolls. Do not commit virtual environments or build
  artifacts. The only `*.pt` files to commit are `dqn_checkpoint.pt` and
  `mcts_selfplay_checkpoint.pt`.
- When generating random seeds for testing, draw 32-bit random ints with
  Python's `secrets.randbits(32)`. This is the largest range that
  `np.random.RandomState`, `env.seed`, and `DQNConfig.seed` all accept
  (0 to 2**32 - 1), so the same seed works everywhere, including
  `rng.split_rngs`. Log the seed you used so a failure can be reproduced.
- Prefer typed helpers, immutable tuples/frozen data, relative package imports, and constants for game values. Update `docs/rules.md` when rules, defaults, scoring, or known limitations change.
- Use `uv run ruff format src` to format the codebase.

## Cursor Cloud specific instructions

Cloud Agent VMs can boot from a snapshot whose git checkout is behind GitHub. On first environment setup, pull the latest `master` before exploring or branching:

```bash
git fetch origin master
git pull --ff-only origin master
```

If the session is already on a feature branch, fetch `origin/master` without switching away from that branch, then create new work from the updated `master`.
