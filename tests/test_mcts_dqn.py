"""Tests for MCTS over a DQN, on an untrained network (no checkpoint needed)."""

import numpy as np
import pytest
import torch
from open_spiel.python.pytorch import dqn

from umamusime.bots.base import advance_chance
from umamusime.bots.mcts_dqn import MCTSDQNBot, QNetwork
from umamusime.game import UmaGame
from umamusime.state import UmaState

SEED = 7


def _network(game: UmaGame) -> tuple[torch.nn.Module, QNetwork]:
    module = dqn.MLP(game.observation_tensor_size(), [16, 16], 6, seed=SEED)
    return module, QNetwork(module)


def _decision_state(game: UmaGame, turns: int) -> UmaState:
    state = game.new_initial_state()
    rng = np.random.RandomState(SEED)
    advance_chance(state, rng)
    for _ in range(turns):
        state.apply_action(state.legal_actions()[0])
        advance_chance(state, rng)
    return state


def test_numpy_network_matches_torch() -> None:
    game = UmaGame()
    module, network = _network(game)
    observation = _decision_state(game, turns=8).observation_tensor()
    with torch.inference_mode():
        expected = module(torch.tensor([observation], dtype=torch.float32))[0]
    np.testing.assert_allclose(network(observation), expected.numpy(), rtol=1e-5)


def test_root_starts_from_network_estimates() -> None:
    game = UmaGame()
    _, network = _network(game)
    state = _decision_state(game, turns=8)
    q = network(state.observation_tensor())[state.legal_actions()]

    bot = MCTSDQNBot(network, max_simulations=0)
    prediction = bot.predict(state.clone())
    assert list(prediction.values["q"]) == state.legal_actions()
    np.testing.assert_allclose(list(prediction.values["q"].values()), q)
    assert sum(prediction.values["prior"].values()) == pytest.approx(1.0)
    # With no simulations the choice is the network's greedy action.
    assert prediction.action == state.legal_actions()[int(np.argmax(q))]


def test_search_visits_more_than_one_action() -> None:
    game = UmaGame()
    _, network = _network(game)
    state = _decision_state(game, turns=8)
    bot = MCTSDQNBot(
        network, max_simulations=200, random_state=np.random.RandomState(SEED)
    )
    visits = bot.predict(state.clone()).values["visits"]
    assert sum(visits.values()) == 200
    assert sum(count > 0 for count in visits.values()) > 1


def test_bot_is_repeatable_for_a_seed() -> None:
    game = UmaGame()
    _, network = _network(game)
    state = _decision_state(game, turns=5)

    def predict(seed: int):
        bot = MCTSDQNBot(
            network, max_simulations=40, random_state=np.random.RandomState(seed)
        )
        return bot.predict(state.clone())

    first = predict(SEED)
    assert first.action in state.legal_actions()
    assert set(first.values) == {"visits", "value", "prior", "q"}
    assert predict(SEED) == first
