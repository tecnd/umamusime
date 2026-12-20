"""MCTS over a DQN, with states valued by a network trained on its own games.

This is stage 2 of issue #37. The search is mcts_dqn.MCTSDQNBot with one
change: a decision state is worth the score so far plus V(s), a state-value
network's estimate of the score still to come. The DQN's Q-values only rank
the actions.

train() runs rounds of self-play: each round plays careers with the latest V,
then refits V on them. The checkpoint holds both networks, because V is
trained alongside one particular DQN. See docs/mcts-selfplay-tuning.md.
"""

import copy
import dataclasses
import multiprocessing as mp
import os
import pathlib
import statistics
import time
from collections.abc import Sequence

import numpy as np
import torch
from torch import nn

from ..game import UmaGame
from ..rng import split_rngs
from ..state import UmaState
from . import base, dqn, mcts_dqn

CHECKPOINT = pathlib.Path("mcts_selfplay_checkpoint.pt")
# V is fitted in thousands of points.
_SCALE = 1000.0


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


class _ExploringBot:
    """Samples its opening actions by visits and records what it saw."""

    def __init__(
        self, bot: MCTSSelfPlayBot, rng: np.random.RandomState, explore: int
    ) -> None:
        self._bot = bot
        self._rng = rng
        self._explore = explore
        self.observations: list[np.ndarray] = []
        self.scores: list[float] = []

    def predict(self, state: UmaState) -> base.Prediction:
        prediction = self._bot.predict(state)
        if len(self.scores) < self._explore:
            actions = list(prediction.values["visits"])
            visits = np.array(list(prediction.values["visits"].values()), float)
            chosen = self._rng.choice(len(actions), p=visits / visits.sum())
            prediction = base.Prediction(actions[int(chosen)], prediction.values)
        self.observations.append(np.asarray(state.observation_tensor(), np.float32))
        self.scores.append(state.returns()[0])
        return prediction


# Set in each worker process by _init_worker.
_worker: tuple[nn.Module, ValueNetwork | None, SelfPlayConfig] | None = None


def _init_worker(
    q_network: nn.Module, value_network: ValueNetwork | None, config: SelfPlayConfig
) -> None:
    global _worker
    torch.set_num_threads(1)
    _worker = (q_network, value_network, config)


def _self_play_career(seed: int) -> _Career:
    assert _worker is not None
    q_network, value_network, config = _worker
    rng = split_rngs(seed).bot_rng
    search = MCTSSelfPlayBot(
        q_network,
        value_network,
        max_simulations=config.max_simulations,
        random_state=rng,
    )
    bot = _ExploringBot(search, rng, config.explore_decisions)
    state = base.play(bot, seed=seed).state
    return _Career(
        np.array(bot.observations),
        np.array(bot.scores),
        state.returns()[0],
        not state.ended_by_race_fail(),
    )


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
        draw = np.random.default_rng(stream)
        seeds = [int(s) for s in draw.integers(0, 2**32, config.careers_per_round)]
        # Round 1 plays the plain search over the DQN; V is not fitted yet.
        with mp.get_context("spawn").Pool(
            processes or os.cpu_count(),
            _init_worker,
            (q_network, network if index else None, config),
        ) as pool:
            careers = pool.map(_self_play_career, seeds, chunksize=1)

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

    Training takes hours; see docs/mcts-selfplay-tuning.md.
    """
    if not checkpoint.exists():
        train(checkpoint=checkpoint)
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = load_bot(checkpoint, random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    args = base.parse_play_args(
        "Play one career with MCTS over the self-play value network, training a "
        "checkpoint first if missing (about 3 hours on 16 threads).",
        default_seed=42,
    )
    if CHECKPOINT.exists():
        print(f"Loading {CHECKPOINT}")
    else:
        print(f"Training {CHECKPOINT}; this takes hours...")
        print(f"Trained in {train():.1f}s")
    result = play(seed=args.seed)
    base.print_result(result)
    base.write_trace(result, args.trace)


if __name__ == "__main__":
    main()
