"""MCTS guided by a trained DQN: Q-values give priors and leaf values.

Stage 1 of an AlphaZero-style bot (issue #37). The network is the frozen
DQN checkpoint; nothing here trains it. With per-turn rewards and discount
1.0, a Q-value estimates the score still to come, so a decision is worth
its score so far plus the best legal Q-value. The search uses that instead
of random rollouts.

The tree is a small PUCT search rather than OpenSpiel's MCTSBot. MCTSBot
scores an unvisited child as 0 while visited children sit near the career
score (thousands of points), so the first child it tries keeps every later
visit and the search only repeats the network's greedy choice. Here an
unvisited child starts at the network's estimate for it.
See docs/mcts-dqn-tuning.md.
"""

from __future__ import annotations

import math
import pathlib
from collections.abc import Sequence

import numpy as np
from torch import nn

from ..game import UmaGame
from ..rng import sample_outcome, split_rngs
from ..state import UmaState
from . import base, dqn
from .mcts_sampled_futures import sample_future_placements

# On the 48 paired seeds of docs/mcts-tuning.md these beat greedy DQN on
# the same checkpoint by +286 ± 72, and by +426 ± 131 on 48 fresh seeds,
# at about 5.5 s per game. uct_c from 300 to 1000, sampled futures, and
# 1000 simulations were all within noise. See docs/mcts-dqn-tuning.md.
# Exploration weight, in score points, of the PUCT bonus.
UCT_C = 1000.0
MAX_SIMULATIONS = 300
# Softmax temperature over legal Q-values, in score points, for the priors.
PRIOR_TEMPERATURE = 50.0


class QNetwork:
    """A DQN Q-network's weights evaluated in NumPy.

    MCTS asks for one observation at a time, and Torch's per-call overhead
    would dominate a network this small.
    """

    def __init__(self, module: nn.Module) -> None:
        linears = [layer for layer in module.modules() if isinstance(layer, nn.Linear)]
        if not linears:
            raise ValueError("Q-network has no linear layers")
        self._layers = tuple(
            (
                layer.weight.detach().cpu().numpy().T.astype(np.float64),
                layer.bias.detach().cpu().numpy().astype(np.float64),
            )
            for layer in linears
        )

    def __call__(self, observation: Sequence[float]) -> np.ndarray:
        hidden = np.asarray(observation, dtype=np.float64)
        last = len(self._layers) - 1
        for index, (weight, bias) in enumerate(self._layers):
            hidden = hidden @ weight + bias
            if index < last:
                np.maximum(hidden, 0.0, out=hidden)
        return hidden


def _legal_q(network: QNetwork, state: UmaState) -> tuple[list[int], np.ndarray]:
    legal_actions = state.legal_actions()
    return legal_actions, network(state.observation_tensor())[legal_actions]


def _priors(q: np.ndarray, temperature: float) -> np.ndarray:
    if temperature <= 0:
        return np.full(len(q), 1.0 / len(q))
    weights = np.exp((q - q.max()) / temperature)
    return weights / weights.sum()


class _Node:
    """A decision state in the tree, with per-action statistics.

    `estimates` is the network's total-score estimate for each action: the
    score so far plus its Q-value. An action with no visits is valued at
    its estimate.
    """

    __slots__ = ("actions", "children", "estimates", "priors", "totals", "visits")

    def __init__(self, actions: list[int], estimates: np.ndarray, priors: np.ndarray):
        self.actions = actions
        self.estimates = estimates
        self.priors = priors
        self.visits = np.zeros(len(actions))
        self.totals = np.zeros(len(actions))
        # (action index, chance outcomes to the next decision) -> child node.
        self.children: dict[tuple[int, tuple[int, ...]], _Node] = {}

    def values(self) -> np.ndarray:
        visited = self.visits > 0
        return np.where(
            visited, self.totals / np.where(visited, self.visits, 1), self.estimates
        )


class MCTSDQNBot:
    """PUCT search scored by a DQN.

    Chance outcomes are sampled on the way down; each distinct sequence of
    outcomes between two decisions gets its own child node. With six
    placement chance nodes a turn, nearly every simulation reaches a new
    next-turn node, so the search is close to a one-decision look-ahead
    that averages the network's value over sampled next turns.
    sample_futures=True searches one sampled placement future per decision
    instead, as the sampled-futures MCTS bot does; it was no better.
    """

    def __init__(
        self,
        network: QNetwork,
        *,
        uct_c: float = UCT_C,
        max_simulations: int = MAX_SIMULATIONS,
        prior_temperature: float = PRIOR_TEMPERATURE,
        sample_futures: bool = False,
        random_state: np.random.RandomState | None = None,
    ) -> None:
        self._network = network
        self._uct_c = uct_c
        self._max_simulations = max_simulations
        self._prior_temperature = prior_temperature
        self._sample_futures = sample_futures
        self._random_state = random_state or np.random.RandomState()

    def _expand(self, state: UmaState) -> tuple[_Node, float]:
        """A new node for a decision state, and that state's estimated value."""
        actions, q = _legal_q(self._network, state)
        node = _Node(
            actions, state.returns()[0] + q, _priors(q, self._prior_temperature)
        )
        return node, float(node.estimates.max())

    def _select(self, node: _Node) -> int:
        bonus = (
            self._uct_c
            * node.priors
            * math.sqrt(max(node.visits.sum(), 1.0))
            / (1.0 + node.visits)
        )
        return int(np.argmax(node.values() + bonus))

    def _simulate(self, node: _Node, state: UmaState) -> float:
        """Walk down from node (whose state is `state`, mutated), back up a value."""
        index = self._select(node)
        state.apply_action(node.actions[index])
        outcomes: list[int] = []
        while not state.is_terminal() and state.is_chance_node():
            outcome = sample_outcome(state.chance_outcomes(), self._random_state)
            outcomes.append(outcome)
            state.apply_action(outcome)
        if state.is_terminal():
            value = state.returns()[0]
        else:
            key = (index, tuple(outcomes))
            child = node.children.get(key)
            if child is None:
                node.children[key], value = self._expand(state)
            else:
                value = self._simulate(child, state)
        node.visits[index] += 1
        node.totals[index] += value
        return value

    def search(self, state: UmaState) -> _Node:
        """Run the simulations from a decision state; return the root."""
        if self._sample_futures:
            future = sample_future_placements(state.get_game(), self._random_state)
            state = state.with_future_placements(future)
        root, _ = self._expand(state)
        for _ in range(self._max_simulations):
            self._simulate(root, state.clone())
        return root

    def predict(self, state: UmaState) -> base.Prediction:
        root = self.search(state)
        values = root.values()
        # Most visits, then the higher value.
        best = max(range(len(root.actions)), key=lambda i: (root.visits[i], values[i]))
        q = root.estimates - state.returns()[0]
        return base.Prediction(
            action=root.actions[best],
            values={
                "visits": dict(zip(root.actions, root.visits.tolist())),
                "value": {
                    action: float(values[i])
                    for i, action in enumerate(root.actions)
                    if root.visits[i]
                },
                "prior": dict(zip(root.actions, root.priors.tolist())),
                "q": dict(zip(root.actions, q.tolist())),
            },
        )


def load_bot(
    checkpoint: pathlib.Path = dqn._CHECKPOINT,
    *,
    game: UmaGame | None = None,
    random_state: np.random.RandomState | None = None,
    **kwargs,
) -> MCTSDQNBot:
    """A search bot over a saved DQN checkpoint; never trains.

    Raises FileNotFoundError when the checkpoint is missing.
    """
    network = QNetwork(dqn.load_bot(checkpoint, game=game)._agent._q_network)
    return MCTSDQNBot(network, random_state=random_state, **kwargs)


def play(
    *,
    checkpoint: pathlib.Path = dqn._CHECKPOINT,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    """Play one career, training and saving a DQN checkpoint first if missing."""
    game = game or UmaGame()
    if not checkpoint.exists():
        dqn.train(checkpoint=checkpoint, game=game)
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = load_bot(checkpoint, game=game, random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    args = base.parse_play_args(
        "Play one career with MCTS over the DQN checkpoint, training it first "
        "if missing.",
        default_seed=42,
    )
    result = play(seed=args.seed)
    base.print_result(result)
    base.write_trace(result, args.trace)


if __name__ == "__main__":
    main()
