"""MCTS over a DQN, with states valued by a network trained on its own games.

This is stage 2 of issue #37. The search is mcts_dqn.MCTSDQNBot with one
change: a decision state is worth the score so far plus V(s), a state-value
network's estimate of the score still to come. The DQN's Q-values only rank
the actions.

train() runs rounds of self-play: each round plays careers with the latest V,
then refits V on them. Training careers are played side by side in batches,
which is far faster than MCTSSelfPlayBot playing them singly. The checkpoint
holds both networks, because V is trained alongside one particular DQN. See
docs/mcts-selfplay-tuning.md.
"""

import copy
import dataclasses
import math
import multiprocessing as mp
import os
import pathlib
import statistics
import time
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from ..actions import NUM_ACTIONS
from ..batch import BatchModel
from ..calendar import MAX_TURNS
from ..game import UmaGame
from ..rng import split_rngs
from ..state import UmaState
from . import base, dqn, mcts_dqn

CHECKPOINT = pathlib.Path("mcts_selfplay_checkpoint.pt")
# V is fitted in thousands of points.
_SCALE = 1000.0
# Careers a training worker plays side by side. More is faster per career, but
# leaves workers idle at the end of a round.
_CAREERS_PER_TASK = 250


@dataclasses.dataclass(frozen=True)
class SelfPlayConfig:
    """Training settings; see docs/mcts-selfplay-tuning.md."""

    rounds: int = 15
    careers_per_round: int = 1000
    max_simulations: int = mcts_dqn.MAX_SIMULATIONS
    # Sample the action in proportion to root visits for this many opening
    # decisions of each self-play career, for some variety in the data.
    explore_decisions: int = 10
    # Fit on the careers of this many latest rounds.
    buffer_rounds: int = 2
    # Targets are the score gained over this many decisions plus V there.
    n_step: int = 8
    # Refits per round, each against targets from a frozen copy of V.
    inner_rounds: int = 3
    epochs: int = 60
    # Round 1 first fits actual remaining scores for this many epochs.
    first_epochs: int = 120
    learning_rate: float = 3e-4
    batch_size: int = 256
    seed: int = 20261218


CONFIG = SelfPlayConfig()


def _linears(module: nn.Module) -> list[nn.Linear]:
    return [m for m in module.modules() if isinstance(m, nn.Linear)]


class ValueNetwork(nn.Module):
    """V(s): the score still to come, in score points.

    Starts from the DQN's hidden layers, with an output layer that averages
    the DQN's action outputs, so an unfitted V predicts the mean Q-value.
    """

    def __init__(self, q_network: nn.Module) -> None:
        super().__init__()
        first, second, last = _linears(q_network)
        self.trunk = nn.Sequential(
            copy.deepcopy(first), nn.ReLU(), copy.deepcopy(second), nn.ReLU()
        )
        self.head = nn.Linear(last.in_features, 1)
        with torch.no_grad():
            self.head.weight.copy_(last.weight.mean(0, keepdim=True) / _SCALE)
            self.head.bias.copy_(last.bias.mean().reshape(1) / _SCALE)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.head(self.trunk(x))[..., 0] * _SCALE


class _NumpyMLP:
    """A ReLU network's linear layers in NumPy, faster than Torch per state."""

    def __init__(self, module: nn.Module, output_scale: float = 1.0) -> None:
        self._layers = [
            (
                m.weight.detach().cpu().numpy().T.astype(np.float64),
                m.bias.detach().cpu().numpy().astype(np.float64),
            )
            for m in _linears(module)
        ]
        weight, bias = self._layers[-1]
        self._layers[-1] = (weight * output_scale, bias * output_scale)

    def __call__(self, observation: Sequence[float]) -> np.ndarray:
        hidden = np.asarray(observation, dtype=np.float64)
        last = len(self._layers) - 1
        for index, (weight, bias) in enumerate(self._layers):
            hidden = hidden @ weight + bias
            if index < last:
                np.maximum(hidden, 0.0, out=hidden)
        return hidden


class MCTSSelfPlayBot(mcts_dqn.MCTSDQNBot):
    """The MCTS-over-DQN search with decision states scored by V.

    An unvisited action starts at score + V(s) + Q(s, a) - max Q(s): the
    DQN's ranking, shifted to V's level. value_network=None scores states
    with the DQN instead, which is the plain MCTS-over-DQN search.
    """

    def __init__(
        self, q_network: nn.Module, value_network: ValueNetwork | None, **kwargs
    ) -> None:
        super().__init__(q_network, **kwargs)
        self._q = _NumpyMLP(q_network)
        self._v = None if value_network is None else _NumpyMLP(value_network, _SCALE)

    def _expand(self, state: UmaState) -> tuple[mcts_dqn._Node, float]:
        actions = state.legal_actions()
        observation = state.observation_tensor()
        q = self._q(observation)[actions]
        score = state.returns()[0]
        if self._v is None:
            value = score + float(q.max())
        else:
            value = score + float(self._v(observation)[0])
        priors = mcts_dqn._priors(q, self._prior_temperature)
        return mcts_dqn._Node(actions, value + (q - q.max()), priors), value


# ----- Self-play -----------------------------------------------------------


@dataclasses.dataclass(frozen=True)
class _Career:
    """One self-play career: an entry per decision, then how it ended."""

    observations: np.ndarray
    scores: np.ndarray
    final_score: float
    finished: bool


class _BatchSearch:
    """The search of MCTSSelfPlayBot, for many careers at the same turn.

    Each career still runs its simulations one after another; the batch is
    across careers. With 46,656 layouts a turn, a simulation almost never meets
    the same next turn twice, so there is no tree: each career keeps visits and
    totals for its six actions, and a repeated next turn is simply valued again.
    """

    def __init__(
        self,
        model: BatchModel,
        q_network: nn.Module,
        value_network: ValueNetwork | None,
        *,
        max_simulations: int,
        generator: torch.Generator,
    ) -> None:
        self._model = model
        self._q_network = q_network
        self._value_network = value_network
        self._max_simulations = max_simulations
        self._generator = generator

    def _values(self, observations: torch.Tensor) -> torch.Tensor:
        """The score still to come, per observation."""
        if self._value_network is None:
            return self._q_network(observations).amax(1)
        return self._value_network(observations)

    def visits(
        self,
        turn: int,
        rows: torch.Tensor,
        skill_points: torch.Tensor,
        subsets: torch.Tensor,
        observations: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """(rows, actions) visit counts and mean values after every simulation.

        Values are the score still to come, unlike MCTSDQNBot's, which add the
        score so far. That shifts all of a career's actions alike.
        """
        count, following = len(rows), self._model.next_turn[turn]
        q = self._q_network(observations).double()
        shortfall = q - q.amax(1, keepdim=True)
        estimates = self._values(observations).double()[:, None] + shortfall
        priors = torch.softmax(q / mcts_dqn.PRIOR_TEMPERATURE, dim=1)

        # Every action can end two ways: failure first, then success.
        actions = torch.arange(NUM_ACTIONS, dtype=torch.int32).repeat(count)
        repeated = rows.repeat_interleave(NUM_ACTIONS, 0)
        attending = subsets.reshape(-1)
        chances = self._model.failure_chance(turn, repeated, actions, attending)
        chances = chances.view(count, NUM_ACTIONS)
        after = self._model.step(
            turn,
            repeated.repeat(2, 1),
            actions.repeat(2),
            attending.repeat(2),
            torch.arange(2).repeat_interleave(len(repeated)) == 1,
        )
        points_after = after.skill_points + skill_points.repeat_interleave(
            NUM_ACTIONS
        ).repeat(2)

        placements = self._model.sample_placements(
            self._max_simulations * count, self._generator
        ).view(self._max_simulations, count, -1)
        rolls = torch.rand(self._max_simulations, count, generator=self._generator)
        careers = torch.arange(count)
        visits = torch.zeros(count, NUM_ACTIONS, dtype=torch.float64)
        totals = torch.zeros_like(visits)
        values = estimates
        for simulation in range(self._max_simulations):
            bonus = (
                mcts_dqn.UCT_C
                * priors
                # Every simulation so far visited one action of every career.
                * math.sqrt(max(simulation, 1))
                / (1.0 + visits)
            )
            chosen = (values + bonus).argmax(1)
            success = rolls[simulation] >= chances[careers, chosen]
            # Where this result is in `after`.
            result = (success * count + careers) * NUM_ACTIONS + chosen
            gained = after.rewards[result]
            if following < MAX_TURNS:
                reached = self._model.observations(
                    following,
                    after.rows[result],
                    points_after[result],
                    placements[simulation],
                )
                gained = gained + after.alive[result] * self._values(reached)
            visits[careers, chosen] += 1
            totals[careers, chosen] += gained
            values = torch.where(visits > 0, totals / visits.clamp_min(1), estimates)
        return visits, values


def _play_careers(
    model: BatchModel, search: _BatchSearch, count: int, explore: int, seed: int
) -> list[_Career]:
    """Play `count` careers side by side with the search.

    The first `explore` decisions sample an action in proportion to its visits.
    """
    generator = torch.Generator().manual_seed(seed)
    state = model.game.new_initial_state()
    turn = state.turn
    rows = model.row(state).repeat(count, 1)
    skill_points = torch.full((count,), state.stats[5])
    scores = torch.full((count,), state.returns()[0], dtype=torch.float64)
    # The careers still going, which `rows` and `skill_points` follow.
    playing = torch.arange(count)
    seen: list[tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = []
    while turn < MAX_TURNS and len(rows):
        placements = model.sample_placements(len(rows), generator)
        subsets = model.subsets(placements)
        observations = model.observations(turn, rows, skill_points, placements)
        seen.append((playing, observations, scores[playing]))
        visits, values = search.visits(turn, rows, skill_points, subsets, observations)
        if len(seen) <= explore:
            actions = torch.multinomial(visits, 1, generator=generator)[:, 0]
        else:
            # Most visits, then the higher value.
            most = visits == visits.amax(1, keepdim=True)
            actions = values.masked_fill(~most, -math.inf).argmax(1)
        attending = subsets.gather(1, actions[:, None])[:, 0]
        actions = actions.int()
        chance = model.failure_chance(turn, rows, actions, attending)
        success = torch.rand(len(rows), generator=generator) >= chance
        step = model.step(turn, rows, actions, attending, success)
        scores[playing] += step.rewards
        rows, playing = step.rows[step.alive], playing[step.alive]
        skill_points = (skill_points + step.skill_points)[step.alive]
        turn = model.next_turn[turn]

    # A career's decisions are the first of `seen`, up to where it ended.
    observed = torch.zeros(count, len(seen), seen[0][1].shape[1])
    scores_seen = torch.zeros(count, len(seen), dtype=torch.float64)
    decisions = torch.zeros(count, dtype=torch.long)
    for index, (careers, observations, so_far) in enumerate(seen):
        observed[careers, index] = observations
        scores_seen[careers, index] = so_far
        decisions[careers] += 1
    finished = set(playing.tolist())
    return [
        _Career(
            observed[career, :length].numpy().copy(),
            scores_seen[career, :length].numpy().copy(),
            float(scores[career]),
            career in finished,
        )
        for career, length in enumerate(decisions.tolist())
    ]


# Set in each worker process by _init_worker.
_worker: tuple[BatchModel, nn.Module, ValueNetwork | None, SelfPlayConfig] | None = None


def _init_worker(
    q_network: nn.Module, value_network: ValueNetwork | None, config: SelfPlayConfig
) -> None:
    global _worker
    torch.set_num_threads(1)
    _worker = (BatchModel(UmaGame()), q_network, value_network, config)


@torch.inference_mode()
def _self_play_careers(task: tuple[int, int]) -> list[_Career]:
    """Play one task's careers from (seed, number of careers)."""
    assert _worker is not None
    seed, count = task
    model, q_network, value_network, config = _worker
    # Separate streams, as split_rngs does for a single career.
    career_seed, search_seed = (
        int(stream.generate_state(1, np.uint64)[0] >> 1)
        for stream in np.random.SeedSequence(seed).spawn(2)
    )
    search = _BatchSearch(
        model,
        q_network,
        value_network,
        max_simulations=config.max_simulations,
        generator=torch.Generator().manual_seed(search_seed),
    )
    return _play_careers(model, search, count, config.explore_decisions, career_seed)


def _tasks(careers: int, stream: np.random.SeedSequence) -> list[tuple[int, int]]:
    """Split a round's careers into (seed, number of careers) for the workers."""
    sizes = [_CAREERS_PER_TASK] * (careers // _CAREERS_PER_TASK)
    if careers % _CAREERS_PER_TASK:
        sizes.append(careers % _CAREERS_PER_TASK)
    seeds = np.random.default_rng(stream).integers(0, 2**32, len(sizes))
    return [(int(seed), size) for seed, size in zip(seeds, sizes)]


# ----- Fitting V -----------------------------------------------------------


def _targets(
    careers: Sequence[_Career], n_step: int | None, frozen: ValueNetwork
) -> np.ndarray:
    """Score gained over the next n_step decisions plus the frozen V there.

    Uses the actual remaining score where the career ends sooner, and
    everywhere when n_step is None.
    """
    targets = []
    for career in careers:
        target = career.final_score - career.scores
        if n_step is not None and len(target) > n_step:
            with torch.no_grad():
                later = frozen(torch.from_numpy(career.observations[n_step:]))
            gained = career.scores[n_step:] - career.scores[:-n_step]
            target[:-n_step] = gained + later.numpy().astype(np.float64)
        targets.append(target)
    return np.concatenate(targets)


def _observations(careers: Sequence[_Career]) -> torch.Tensor:
    return torch.from_numpy(np.concatenate([c.observations for c in careers]))


def _fit(
    network: ValueNetwork,
    train_careers: Sequence[_Career],
    held_out: Sequence[_Career],
    *,
    n_step: int | None,
    epochs: int,
    config: SelfPlayConfig,
    generator: torch.Generator,
) -> None:
    """Fit V in place, keeping the epoch with the lowest held-out error."""
    frozen = copy.deepcopy(network)
    x, held_out_x = _observations(train_careers), _observations(held_out)
    y, held_out_y = (
        torch.tensor(_targets(careers, n_step, frozen) / _SCALE, dtype=torch.float32)
        for careers in (train_careers, held_out)
    )
    optimizer = torch.optim.Adam(network.parameters(), lr=config.learning_rate)
    best_error = float("inf")
    best_weights = copy.deepcopy(network.state_dict())
    for _ in range(epochs):
        for batch in torch.randperm(len(x), generator=generator).split(
            config.batch_size
        ):
            loss = ((network(x[batch]) / _SCALE - y[batch]) ** 2).mean()
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        with torch.no_grad():
            error = ((network(held_out_x) / _SCALE - held_out_y) ** 2).mean().item()
        if error < best_error:
            best_error = error
            best_weights = copy.deepcopy(network.state_dict())
    network.load_state_dict(best_weights)


# ----- Training and loading ------------------------------------------------


def _save(
    q_network: nn.Module, value_network: ValueNetwork, path: pathlib.Path
) -> None:
    torch.save(
        {
            "q_network": q_network.state_dict(),
            "value_network": value_network.state_dict(),
        },
        path,
    )


def train(
    *,
    checkpoint: pathlib.Path = CHECKPOINT,
    dqn_checkpoint: pathlib.Path = dqn._CHECKPOINT,
    config: SelfPlayConfig = CONFIG,
    processes: int | None = None,
) -> float:
    """Train V by self-play over a DQN, overwrite the checkpoint, return seconds.

    Trains the DQN first if its checkpoint is missing. Self-play uses
    `processes` worker processes (default: one per CPU) and always plays the
    default game, because a custom UmaGame can't be sent to them. Prints a line
    per round, and saves after every round so a stopped run keeps its progress.
    """
    started = time.perf_counter()
    if not dqn_checkpoint.exists():
        dqn.train(checkpoint=dqn_checkpoint)
    q_network = dqn.load_bot(dqn_checkpoint)._agent._q_network.cpu()
    network = ValueNetwork(q_network)
    generator = torch.Generator().manual_seed(config.seed)
    seed_streams = np.random.SeedSequence(config.seed).spawn(config.rounds)
    buffer: list[list[_Career]] = []
    for index, stream in enumerate(seed_streams):
        tasks = _tasks(config.careers_per_round, stream)
        # Round 1 plays the plain search over the DQN; V is not fitted yet.
        with mp.get_context("spawn").Pool(
            processes or os.cpu_count(),
            _init_worker,
            (q_network, network if index else None, config),
        ) as pool:
            played = pool.map(_self_play_careers, tasks, chunksize=1)
        careers = [career for task in played for career in task]

        buffer = [*buffer, careers][-config.buffer_rounds :]
        pooled = [career for chunk in buffer for career in chunk]
        order = np.random.default_rng(index + 1).permutation(len(pooled))
        held_out_count = max(1, len(pooled) // 10)
        held_out = [pooled[i] for i in order[:held_out_count]]
        training = [pooled[i] for i in order[held_out_count:]]
        fits: list[tuple[int | None, int]] = [
            (config.n_step, config.epochs)
        ] * config.inner_rounds
        if index == 0:
            fits.insert(0, (None, config.first_epochs))
        for n_step, epochs in fits:
            _fit(
                network,
                training,
                held_out,
                n_step=n_step,
                epochs=epochs,
                config=config,
                generator=generator,
            )
        _save(q_network, network, checkpoint)
        print(
            f"Round {index + 1}/{config.rounds}: self-play mean "
            f"{statistics.fmean(c.final_score for c in careers):.0f}, finished "
            f"{sum(c.finished for c in careers)}/{len(careers)}, "
            f"{time.perf_counter() - started:.0f}s elapsed",
            flush=True,
        )
    return time.perf_counter() - started


def load_bot(
    checkpoint: pathlib.Path = CHECKPOINT,
    *,
    random_state: np.random.RandomState | None = None,
    **kwargs,
) -> MCTSSelfPlayBot:
    """A search bot from a saved checkpoint; never trains.

    Raises FileNotFoundError when the checkpoint is missing.
    """
    if not checkpoint.exists():
        raise FileNotFoundError(
            f"Self-play checkpoint {checkpoint} not found; restore it from git or "
            "train one with `uv run python -m umamusime.bots.mcts_selfplay`"
        )
    weights = torch.load(checkpoint)
    _, agent = dqn._make_env_and_agent()
    q_network = agent._q_network.cpu()
    q_network.load_state_dict(weights["q_network"])
    value_network = ValueNetwork(q_network)
    value_network.load_state_dict(weights["value_network"])
    return MCTSSelfPlayBot(
        q_network, value_network, random_state=random_state, **kwargs
    )


def play(
    *,
    checkpoint: pathlib.Path = CHECKPOINT,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    """Play one career, training and saving a checkpoint first if missing.

    Training takes a while; see docs/mcts-selfplay-tuning.md.
    """
    if not checkpoint.exists():
        train(checkpoint=checkpoint)
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = load_bot(checkpoint, random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    args = base.parse_play_args(
        "Play one career with MCTS over the self-play value network, training a "
        "checkpoint first if missing (about 30 minutes on 4 cores).",
        default_seed=42,
    )
    if CHECKPOINT.exists():
        print(f"Loading {CHECKPOINT}")
    else:
        print(f"Training {CHECKPOINT}; this takes about 30 minutes...")
        print(f"Trained in {train():.1f}s")
    result = play(seed=args.seed)
    base.print_result(result)
    base.write_trace(result, args.trace)


if __name__ == "__main__":
    main()
