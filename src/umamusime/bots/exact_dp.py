"""Exact look-ahead over card placements, scored by a learned value function.

Placements are rolled fresh every turn, so a turn can be valued before its
cards land: V_t(career) is the score still to come from the start of turn t.
Given V for the next decision turn, the best play this turn averaged over all
46,656 layouts can be computed exactly from about 330 values (see
umamusime.batch), with no sampling.

train() uses that calculation as the regression target. It works backwards
from the last decision turn, fitting one small network per turn to the exact
values the next turn's network implies. It repeats that for a few sweeps, each
on careers played by the latest networks.

ExactDPBot uses the same calculation to choose actions: by default it averages
exactly over this turn's fail roll and all of next turn, then asks V.

The objective is the career score alone. See docs/exact-dp-tuning.md.
"""

from __future__ import annotations

import dataclasses
import itertools
import multiprocessing as mp
import os
import pathlib
import time
from collections.abc import Callable, Iterable, Mapping, Sequence
from multiprocessing.pool import Pool

import numpy as np
import torch
from torch import nn
from torch.nn.utils import parameters_to_vector, vector_to_parameters

from ..actions import (
    NUM_ACTIONS,
    NUM_STATS,
    REST_ACTION,
    TRAINING_ACTIONS,
    WIT_ACTION,
)
from ..batch import (
    ENERGY,
    FRIENDSHIP,
    NUM_COLUMNS,
    NUM_FACILITIES,
    NUM_SUBSETS,
    STATS,
    USES,
    BatchModel,
)
from ..calendar import MAX_TURNS
from ..cards import SupportCard
from ..game import UmaGame
from ..races import CareerRace
from ..scoring import MAX_STAT, MIN_STAT
from ..state import UmaState
from ..training import (
    MAX_ENERGY,
    MAX_FACILITY_LEVEL,
    MIN_FACILITY_LEVEL,
    RAINBOW_FRIENDSHIP,
    USES_PER_FACILITY_LEVEL,
)
from . import base

CHECKPOINT = pathlib.Path("exact_dp_checkpoint.pt")
# Turns averaged over exactly, counting this one, before asking V.
LOOKAHEAD = 2
# V is fitted in thousands of points.
_SCALE = 1000.0
# Facility uses past this many do nothing.
_MAX_USES = (MAX_FACILITY_LEVEL - MIN_FACILITY_LEVEL) * USES_PER_FACILITY_LEVEL
# Rows expanded at once. Small enough for the CPU cache.
_CHUNK = 16

# Networks as one flat array per decision turn, to save or send to a worker.
Weights = dict[int, np.ndarray]
# Work sent to a training worker at once.
_ROWS_PER_TASK = 256
_CAREERS_PER_TASK = 500

# (decision turn, rows) -> score still to come, per row.
Value = Callable[[int, torch.Tensor], torch.Tensor]


@dataclasses.dataclass(frozen=True)
class ExactDPConfig:
    """Training settings; see docs/exact-dp-tuning.md."""

    # Careers played, and gradient steps per turn, for each sweep. A career
    # gives one training row per turn. Small sweeps first find good careers;
    # large ones then value them accurately.
    sweeps: tuple[tuple[int, int], ...] = (
        *(((1000, 200),) * 6),
        *(((4000, 500),) * 2),
        *(((16_000, 3000),) * 2),
    )
    # Made-up rows added per career row, for states no career reaches.
    scattered: float = 0.2
    # Careers played after each sweep to choose which one to keep.
    evaluation_careers: int = 20_000
    hidden: int = 128
    batch_size: int = 512
    learning_rate: float = 1e-2
    seed: int = 20261222


CONFIG = ExactDPConfig()


# ----- Value function ------------------------------------------------------


class ValueFunction:
    """V_t(row) for every decision turn t: one two-layer ReLU network each."""

    NUM_FEATURES = 44

    def __init__(self, model: BatchModel, hidden: int) -> None:
        self.model = model
        self.networks = {
            turn: nn.Sequential(
                nn.Linear(self.NUM_FEATURES, hidden),
                nn.ReLU(),
                nn.Linear(hidden, hidden),
                nn.ReLU(),
                nn.Linear(hidden, 1),
            )
            for turn in model.decision_turns
        }
        # Per turn: the next race's gate, and the hardest of each stat's gates
        # still to come. The gate on the last turn ends a career that has no
        # score left to earn, so it is not worth preparing for.
        gates: list[tuple[int, int, int, int]] = []
        following = hardest = (0, 0)
        for turn in reversed(range(MAX_TURNS)):
            gate = model.starts[turn].gate
            if gate is not None and model.next_turn[turn] < MAX_TURNS:
                following = gate
                hardest = (max(hardest[0], gate[0]), max(hardest[1], gate[1]))
            gates.append((*following, *hardest))
        self._gates = torch.tensor(gates[::-1], dtype=torch.float32)
        self._energy_steps = torch.arange(4)

    def features(self, turn: int, rows: torch.Tensor) -> torch.Tensor:
        stats = rows[:, STATS]
        friendship = rows[:, FRIENDSHIP]
        margins = stats[:, [0, 1, 0, 1]] - self._gates[turn]
        return torch.cat(
            [
                stats / (MAX_STAT / 2) - 1,
                self.model.stat_scores[stats] / 1900 - 0.5,
                rows[:, ENERGY, None] / (MAX_ENERGY / 2) - 1,
                rows[:, USES].clamp_max(_MAX_USES) / (_MAX_USES / 2) - 1,
                friendship.clamp_max(RAINBOW_FRIENDSHIP) / (RAINBOW_FRIENDSHIP / 2) - 1,
                (friendship >= RAINBOW_FRIENDSHIP).float(),
                margins.clamp_max(0) / 100,
                # A race gate is a cliff in the value, so show distances to it
                # on a finer scale: the next gate, one training short of it,
                # and two short; then the hardest gates.
                (margins[:, :2] / 25).clamp(-1, 1),
                (margins[:, :2] / 50 + 1).clamp(-1, 1),
                (margins[:, :2] / 50 + 2).clamp(-1, 1),
                (margins[:, 2:] / 100).clamp(-1, 1),
                # Failure chances bend at particular energies.
                (rows[:, ENERGY, None] / 25 - self._energy_steps).clamp(0, 1),
            ],
            dim=1,
        )

    def dump(self, turns: Iterable[int] | None = None) -> Weights:
        """Every weight of the given turns' networks (default: all turns)."""
        return {
            turn: parameters_to_vector(self.networks[turn].parameters())
            .detach()
            .numpy()
            .copy()
            for turn in (self.networks if turns is None else turns)
        }

    def load(self, weights: Weights) -> None:
        for turn, vector in weights.items():
            network = self.networks[turn]
            size = sum(p.numel() for p in network.parameters())
            # vector_to_parameters would silently ignore extra values.
            if len(vector) != size:
                raise ValueError(
                    f"Expected {size} weights for turn {turn}, got {len(vector)}; "
                    "retrain after changing the features or networks"
                )
            vector_to_parameters(torch.from_numpy(vector), network.parameters())

    def __call__(self, turn: int, rows: torch.Tensor) -> torch.Tensor:
        return self.networks[turn](self.features(turn, rows))[:, 0] * _SCALE


# ----- Exact look-ahead ----------------------------------------------------


def _continuation(
    model: BatchModel,
    turn: int,
    rows: torch.Tensor,
    actions: torch.Tensor,
    subsets: torch.Tensor,
    success: torch.Tensor,
    value: Value,
) -> torch.Tensor:
    """Score gained by one decision per row, plus the value of what follows."""
    after, rewards, alive = model.step(turn, rows, actions, subsets, success)
    following = model.next_turn[turn]
    if following == MAX_TURNS:
        return rewards
    return rewards + torch.where(alive, value(following, after), 0.0)


class _Outcomes:
    """The distinct results a turn can have, before placements are known.

    One rest, one success per (facility, subset), and the failures. A failure
    does not depend on the cards there, except that rainbowed recovery cards
    still give their energy on wit.
    """

    def __init__(self, model: BatchModel) -> None:
        trainings = sorted(TRAINING_ACTIONS)
        failures = [(action, 0) for action in trainings if action != WIT_ACTION] + [
            (WIT_ACTION, subset)
            for subset in range(NUM_SUBSETS)
            if not subset & ~model.recovery_cards
        ]
        successes = list(itertools.product(trainings, range(NUM_SUBSETS)))
        outcomes = [(REST_ACTION, 0), *successes, *failures]
        self.actions, self.subsets = torch.tensor(outcomes, dtype=torch.int32).unbind(1)
        self.success = torch.tensor(
            [True] * (1 + len(successes)) + [False] * len(failures)
        )
        self.first_failure = 1 + len(successes)
        # The failure each success could have been.
        self.failure_of = torch.tensor(
            [
                failures.index(
                    (a, subset & model.recovery_cards if a == WIT_ACTION else 0)
                )
                for a, subset in successes
            ]
        )


class Planner:
    """Values rows and actions by exact look-ahead, ending in `value`."""

    def __init__(self, model: BatchModel, value: Value) -> None:
        self._model = model
        self._value = value
        self._outcomes = _Outcomes(model)

    def value(self, turn: int, rows: torch.Tensor, lookahead: int) -> torch.Tensor:
        """The score still to come, averaging exactly over `lookahead` turns."""
        if lookahead == 0:
            return self._value(turn, rows)
        return torch.cat(
            [self._backup(turn, chunk, lookahead) for chunk in rows.split(_CHUNK)]
        )

    def _backup(self, turn: int, rows: torch.Tensor, lookahead: int) -> torch.Tensor:
        outcomes, count = self._outcomes, len(rows)
        repeated = rows.repeat(len(outcomes.actions), 1)
        actions = outcomes.actions.repeat_interleave(count)
        subsets = outcomes.subsets.repeat_interleave(count)
        values = _continuation(
            self._model,
            turn,
            repeated,
            actions,
            subsets,
            outcomes.success.repeat_interleave(count),
            lambda following, after: self.value(following, after, lookahead - 1),
        ).view(-1, count)
        first = outcomes.first_failure
        chance = self._model.failure_chance(
            turn,
            repeated[first * count :],
            actions[first * count :],
            subsets[first * count :],
        ).view(-1, count)
        failed = (chance * values[first:])[outcomes.failure_of]
        succeeded = (1 - chance)[outcomes.failure_of] * values[1:first]
        return self._model.expected_best(
            values[0], (succeeded + failed).view(NUM_FACILITIES, NUM_SUBSETS, count)
        )

    def action_values(
        self, turn: int, rows: torch.Tensor, subsets: torch.Tensor, lookahead: int
    ) -> torch.Tensor:
        """(rows, actions) score still to come, with this turn's cards known.

        `lookahead` counts this turn. `subsets` is BatchModel.subsets().
        """
        count = len(rows)
        repeated = rows.repeat_interleave(NUM_ACTIONS, 0)
        actions = torch.arange(NUM_ACTIONS, dtype=torch.int32).repeat(count)
        attending = subsets.reshape(-1)
        chance = self._model.failure_chance(turn, repeated, actions, attending)

        def outcome(success: bool) -> torch.Tensor:
            # Only rows that can end this way, which saves deeper look-ahead.
            possible = (chance < 1) if success else (chance > 0)
            values = torch.zeros(len(repeated))
            if possible.any():
                values[possible] = _continuation(
                    self._model,
                    turn,
                    repeated[possible],
                    actions[possible],
                    attending[possible],
                    torch.full((int(possible.sum()),), success),
                    lambda following, after: self.value(
                        following, after, lookahead - 1
                    ),
                )
            return values

        values = (1 - chance) * outcome(True) + chance * outcome(False)
        return values.view(count, NUM_ACTIONS)


# ----- Playing -------------------------------------------------------------


class ExactDPBot:
    """Plays the action with the best exact look-ahead value. Deterministic."""

    def __init__(self, value: ValueFunction, *, lookahead: int = LOOKAHEAD) -> None:
        if lookahead < 1:
            raise ValueError(f"lookahead must be at least 1, got {lookahead}")
        self._model = value.model
        self._planner = Planner(value.model, value)
        self._lookahead = lookahead

    @torch.inference_mode()
    def predict(self, state: UmaState) -> base.Prediction:
        placements = torch.tensor([[card.placement for card in state.card_states]])
        q = self._planner.action_values(
            state.turn,
            self._model.row(state),
            self._model.subsets(placements),
            self._lookahead,
        )[0].tolist()
        # Like the other bots' values, "value" estimates the final score.
        score = state.returns()[0]
        legal = state.legal_actions()
        return base.Prediction(
            action=max(legal, key=lambda action: q[action]),
            values={"value": {action: score + q[action] for action in legal}},
        )


# ----- Training: careers ---------------------------------------------------

# Rows seen at each decision turn.
RowsByTurn = dict[int, torch.Tensor]


@dataclasses.dataclass(frozen=True)
class _Careers:
    """A share of a sweep's careers, and how they are played."""

    share: float
    # Each career makes random moves at its own rate, from 0 to this. None
    # plays random builds instead of the value function.
    max_noise: float | None
    # Whether a failed race ends the career, as in the real game.
    gates: bool


# Good careers, near-misses around them, and builds the latest networks would
# not choose, so that V is not merely extrapolated there.
_MIXTURE = (
    _Careers(share=0.45, max_noise=0.05, gates=True),
    _Careers(share=0.35, max_noise=0.3, gates=False),
    _Careers(share=0.2, max_noise=None, gates=False),
)
_GREEDY = (_Careers(share=1.0, max_noise=0.0, gates=True),)
# There is no value function to play the first sweep's careers.
_FIRST_MIXTURE = (_Careers(share=1.0, max_noise=None, gates=False),)


def _random_build(
    model: BatchModel,
    turn: int,
    rows: torch.Tensor,
    subsets: torch.Tensor,
    tastes: torch.Tensor,
    generator: torch.Generator,
) -> torch.Tensor:
    """The training a career likes best that is not too likely to fail, or rest.

    `tastes` holds each career's weight per stat, then its failure limit.
    """
    count = len(rows)
    actions = torch.arange(NUM_ACTIONS, dtype=torch.int32).repeat(count)
    repeated = rows.repeat_interleave(NUM_ACTIONS, 0)
    attending = subsets.reshape(-1)
    gains = model.training_gains(turn, repeated, actions, attending)
    liking = (gains.view(count, NUM_ACTIONS, -1) * tastes[:, None, :-1]).sum(2)
    liking *= 0.6 + 0.8 * torch.rand(liking.shape, generator=generator)
    chance = model.failure_chance(turn, repeated, actions, attending)
    risky = chance.view(count, NUM_ACTIONS) > tastes[:, -1:]
    # Rest gains nothing, so it is chosen only when every training is risky.
    return liking.masked_fill(risky, -1.0).argmax(1).int()


def _play_careers(
    planner: Planner,
    model: BatchModel,
    count: int,
    generator: torch.Generator,
    *,
    max_noise: float | None,
    gates: bool,
) -> tuple[RowsByTurn, torch.Tensor]:
    """Play careers together; return the rows met and the final scores."""
    state = model.game.new_initial_state()
    rows = model.row(state).repeat(count, 1)
    scores = torch.full((count,), state.returns()[0])
    playing = torch.arange(count)
    noise = (max_noise or 0.0) * torch.rand(count, generator=generator)
    tastes = torch.rand(count, NUM_STATS + 1, generator=generator) ** 2
    tastes[:, :-1] = 0.15 + 2 * tastes[:, :-1]
    tastes[:, -1] = 0.05 + 0.5 * tastes[:, -1]
    seen: RowsByTurn = {}
    turn = state.turn
    while turn < MAX_TURNS and len(rows):
        seen[turn] = rows
        placements = torch.stack(
            [
                torch.multinomial(p, len(rows), replacement=True, generator=generator)
                for p in model.placement_probabilities
            ],
            dim=1,
        )
        subsets = model.subsets(placements)
        if max_noise is None:
            actions = _random_build(
                model, turn, rows, subsets, tastes[playing], generator
            )
        else:
            values = planner.action_values(turn, rows, subsets, 1)
            random_actions = torch.randint(
                NUM_ACTIONS, (len(rows),), generator=generator
            )
            noisy = torch.rand(len(rows), generator=generator) < noise[playing]
            actions = torch.where(noisy, random_actions, values.argmax(1)).int()
        attending = subsets.gather(1, actions[:, None].long())[:, 0]
        chance = model.failure_chance(turn, rows, actions, attending)
        success = torch.rand(len(rows), generator=generator) >= chance
        rows, rewards, alive = model.step(
            turn, rows, actions, attending, success, gates=gates
        )
        scores[playing] += rewards
        rows, playing = rows[alive], playing[alive]
        turn = model.next_turn[turn]
    return seen, scores


# ----- Training: worker processes ------------------------------------------


class _Worker:
    """Plays careers and computes targets with the networks sent per task."""

    def __init__(self, game: UmaGame, hidden: int) -> None:
        self.model = BatchModel(game)
        self.value = ValueFunction(self.model, hidden)
        self.planner = Planner(self.model, self.value)


# Set in each worker process by _init_worker.
_worker: _Worker | None = None


def _init_worker(
    params: Mapping[str, int | float],
    cards: Sequence[SupportCard],
    races: Sequence[CareerRace],
    hidden: int,
) -> None:
    global _worker
    # One thread each: whole processes scale better than threads in one.
    torch.set_num_threads(1)
    _worker = _Worker(UmaGame(params, cards=cards, races=races), hidden)


@torch.inference_mode()
def _targets_task(task: tuple[int, np.ndarray, Weights]) -> np.ndarray:
    """Exact one-turn look-ahead values: what V at this turn should be."""
    assert _worker is not None
    turn, rows, weights = task
    _worker.value.load(weights)
    return _worker.planner.value(turn, torch.from_numpy(rows), 1).numpy()


@torch.inference_mode()
def _careers_task(
    task: tuple[int, int, float | None, bool, Weights],
) -> tuple[dict[int, np.ndarray], np.ndarray]:
    assert _worker is not None
    seed, count, max_noise, gates, weights = task
    _worker.value.load(weights)
    seen, scores = _play_careers(
        _worker.planner,
        _worker.model,
        count,
        torch.Generator().manual_seed(seed),
        max_noise=max_noise,
        gates=gates,
    )
    return {turn: rows.numpy() for turn, rows in seen.items()}, scores.numpy()


# ----- Training: fitting ---------------------------------------------------


def _fit(
    value: ValueFunction,
    turn: int,
    rows: torch.Tensor,
    targets: torch.Tensor,
    steps: int,
    config: ExactDPConfig,
    generator: torch.Generator,
) -> None:
    """Fit one turn's network in place."""
    network = value.networks[turn]
    x, y = value.features(turn, rows), targets / _SCALE
    last = network[-1]
    assert isinstance(last, nn.Linear)
    with torch.no_grad():
        # Start at the right level: scores to come shrink turn by turn.
        last.bias.add_((y - network(x)[:, 0]).mean())
    optimizer = torch.optim.Adam(
        network.parameters(), lr=config.learning_rate, fused=True
    )
    schedule = torch.optim.lr_scheduler.OneCycleLR(
        optimizer, config.learning_rate, total_steps=steps, pct_start=0.05
    )
    for _ in range(steps):
        batch = torch.randint(len(x), (config.batch_size,), generator=generator)
        # Linear beyond 100 points, so doomed careers do not dominate.
        loss = nn.functional.smooth_l1_loss(network(x[batch])[:, 0], y[batch], beta=0.1)
        optimizer.zero_grad()
        loss.backward()
        optimizer.step()
        schedule.step()


def _scatter(rows: torch.Tensor, generator: torch.Generator) -> torch.Tensor:
    """Rows no career reached, as someone might enter in the sandbox.

    Each quantity comes from a different row, stats are off by up to 30%, and
    energy is anything.
    """
    count = len(rows)
    scattered = torch.stack(
        [
            rows[torch.randint(count, (count,), generator=generator), c]
            for c in range(NUM_COLUMNS)
        ],
        dim=1,
    )
    factors = 0.7 + 0.6 * torch.rand(count, NUM_FACILITIES, generator=generator)
    stats = (scattered[:, STATS] * factors).int()
    scattered[:, STATS] = stats.clamp(MIN_STAT, MAX_STAT)
    scattered[:, ENERGY] = torch.randint(MAX_ENERGY + 1, (count,), generator=generator)
    return scattered


def _careers(
    pool: Pool,
    value: ValueFunction,
    mixture: Sequence[_Careers],
    count: int,
    generator: torch.Generator,
) -> tuple[RowsByTurn, np.ndarray]:
    """Play `count` careers in workers; return the rows by turn and the scores."""
    weights = value.dump()
    tasks = []
    for careers in mixture:
        left = round(careers.share * count)
        while left > 0:
            size = min(left, _CAREERS_PER_TASK)
            seed = int(torch.randint(2**62, (), generator=generator))
            tasks.append((seed, size, careers.max_noise, careers.gates, weights))
            left -= size
    results = pool.map(_careers_task, tasks, chunksize=1)
    rows = {
        turn: torch.from_numpy(
            np.concatenate([seen[turn] for seen, _ in results if turn in seen])
        )
        for turn in value.model.decision_turns
        if any(turn in seen for seen, _ in results)
    }
    return rows, np.concatenate([scores for _, scores in results])


def _sweep(
    pool: Pool,
    value: ValueFunction,
    rows_by_turn: RowsByTurn,
    steps: int,
    config: ExactDPConfig,
    generator: torch.Generator,
    *,
    first: bool,
) -> float:
    """Refit every turn's network, last turn first; return the mean error.

    That is how far, in points, V was from its targets after fitting (RMS).
    """
    model = value.model
    errors = []
    for turn in reversed(model.decision_turns):
        rows = rows_by_turn[turn]
        extra = _scatter(rows, generator)[: round(config.scattered * len(rows))]
        rows = torch.cat([rows, extra])
        following = model.next_turn[turn]
        weights = {} if following == MAX_TURNS else value.dump([following])
        if first and weights:
            # The next turn's network is a better start than random weights.
            value.load({turn: weights[following]})
        tasks = [(turn, chunk.numpy(), weights) for chunk in rows.split(_ROWS_PER_TASK)]
        targets = torch.from_numpy(
            np.concatenate(pool.map(_targets_task, tasks, chunksize=1))
        )
        _fit(value, turn, rows, targets, steps, config, generator)
        with torch.no_grad():
            errors.append((value(turn, rows) - targets).square().mean().sqrt().item())
    return float(np.mean(errors))


# ----- Training and loading ------------------------------------------------


def _save(value: ValueFunction, hidden: int, path: pathlib.Path) -> None:
    weights = value.dump()
    torch.save(
        {
            "game": value.model.fingerprint(),
            "hidden": hidden,
            # One row per decision turn. Half precision moves values by less
            # than a point, and halves the size of the committed file.
            "weights": torch.from_numpy(
                np.stack([weights[turn] for turn in sorted(weights)])
            ).half(),
        },
        path,
    )


def train(
    *,
    checkpoint: pathlib.Path = CHECKPOINT,
    config: ExactDPConfig = CONFIG,
    game: UmaGame | None = None,
    processes: int | None = None,
) -> float:
    """Train V for one deck and race schedule, overwrite the checkpoint.

    Uses `processes` worker processes (default: one per CPU), so call it under
    `if __name__ == "__main__"`. Prints a line per sweep. After each sweep the
    networks play fresh careers, and the checkpoint keeps the best sweep.
    Returns the seconds taken.
    """
    started = time.perf_counter()
    game = game or UmaGame()
    model = BatchModel(game)
    generator = torch.Generator().manual_seed(config.seed)
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(config.seed)
        value = ValueFunction(model, config.hidden)
    best = float("-inf")
    with mp.get_context("spawn").Pool(
        processes or os.cpu_count(),
        _init_worker,
        (game.get_parameters(), game.cards, game.races, config.hidden),
    ) as pool:
        for sweep, (careers, steps) in enumerate(config.sweeps):
            first = sweep == 0
            mixture = _FIRST_MIXTURE if first else _MIXTURE
            rows, _ = _careers(pool, value, mixture, careers, generator)
            error = _sweep(pool, value, rows, steps, config, generator, first=first)
            _, scores = _careers(
                pool, value, _GREEDY, config.evaluation_careers, generator
            )
            if scores.mean() > best:
                best = float(scores.mean())
                _save(value, config.hidden, checkpoint)
            print(
                f"Sweep {sweep + 1}/{len(config.sweeps)}: mean score {scores.mean():.0f} "
                f"with one-turn look-ahead, fit error {error:.0f}, "
                f"{time.perf_counter() - started:.0f}s elapsed",
                flush=True,
            )
    return time.perf_counter() - started


def load_bot(
    checkpoint: pathlib.Path = CHECKPOINT,
    *,
    game: UmaGame | None = None,
    lookahead: int = LOOKAHEAD,
) -> ExactDPBot:
    """A bot from a saved checkpoint; never trains.

    Raises FileNotFoundError when the checkpoint is missing, and ValueError
    when it was trained for a different deck, race schedule, or set of rules.
    """
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Exact DP checkpoint {checkpoint} not found; restore it from git or "
            "train one with `uv run python -m umamusime.bots.exact_dp`"
        )
    saved = torch.load(checkpoint)
    model = BatchModel(game or UmaGame())
    if saved["game"] != model.fingerprint():
        raise ValueError(
            f"Exact DP checkpoint {checkpoint} was trained for a different deck, "
            "race schedule, or rules; train one for this game with exact_dp.train()"
        )
    value = ValueFunction(model, saved["hidden"])
    weights = saved["weights"].float().numpy()
    value.load(dict(zip(model.decision_turns, weights, strict=True)))
    return ExactDPBot(value, lookahead=lookahead)


def play(
    *,
    checkpoint: pathlib.Path = CHECKPOINT,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    """Play one career, training and saving a checkpoint first if missing."""
    game = game or UmaGame()
    if not checkpoint.exists():
        train(checkpoint=checkpoint, game=game)
    return base.play(load_bot(checkpoint, game=game), game=game, seed=seed)


def main() -> None:
    args = base.parse_play_args(
        "Play one career with exact look-ahead over card placements, training a "
        "checkpoint first if missing.",
        default_seed=42,
    )
    if CHECKPOINT.exists():
        print(f"Loading {CHECKPOINT}")
    else:
        print(f"Training {CHECKPOINT}...")
        print(f"Trained in {train():.1f}s")
    result = play(seed=args.seed)
    base.print_result(result)
    base.write_trace(result, args.trace)


if __name__ == "__main__":
    main()
