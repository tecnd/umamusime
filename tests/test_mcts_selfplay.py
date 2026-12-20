"""Tests for the self-play search bot and its training."""

import dataclasses
import pathlib

import numpy as np
import torch
from open_spiel.python.pytorch import dqn as openspiel_dqn

from umamusime.bots import mcts_selfplay
from umamusime.bots.base import advance_chance
from umamusime.bots.mcts_selfplay import MCTSSelfPlayBot, ValueNetwork
from umamusime.game import UmaGame
from umamusime.state import UmaState

SEED = 7


def _decision_state() -> UmaState:
    state = UmaGame().new_initial_state()
    advance_chance(state, np.random.RandomState(SEED))
    return state


def test_unfitted_value_is_the_mean_q() -> None:
    size = UmaGame().observation_tensor_size()
    q_network = openspiel_dqn.MLP(size, [16, 16], 6, seed=SEED)
    x = torch.rand(4, size)
    with torch.no_grad():
        torch.testing.assert_close(
            ValueNetwork(q_network)(x), q_network(x).mean(1), rtol=1e-4, atol=1e-4
        )


def test_v_sets_the_level_and_q_ranks_the_actions() -> None:
    state = _decision_state()
    q_network = openspiel_dqn.MLP(
        UmaGame().observation_tensor_size(), [16, 16], 6, seed=SEED
    )
    value_network = ValueNetwork(q_network)
    observation = torch.tensor(state.observation_tensor(), dtype=torch.float32)
    with torch.no_grad():
        value_network.head.bias.add_(2.0)  # 2,000 points
        q = q_network(observation[None])[0].numpy()[state.legal_actions()]
        value = state.returns()[0] + float(value_network(observation[None])[0])
    node, estimate = MCTSSelfPlayBot(q_network, value_network)._expand(state)
    np.testing.assert_allclose(estimate, value, rtol=1e-5)
    np.testing.assert_allclose(node.estimates, value + q - q.max(), rtol=1e-5)


def test_targets_bootstrap_then_use_the_actual_outcome() -> None:
    size = 5
    network = ValueNetwork(openspiel_dqn.MLP(size, [4, 4], 6, seed=SEED))
    career = mcts_selfplay._Career(
        np.random.RandomState(SEED).rand(4, size).astype(np.float32),
        np.array([0.0, 10.0, 30.0, 60.0]),
        100.0,
        True,
    )
    actual = mcts_selfplay._targets([career], None, network)
    np.testing.assert_allclose(actual, [100, 90, 70, 40])
    with torch.no_grad():
        later = network(torch.from_numpy(career.observations[2:])).numpy()
    bootstrapped = mcts_selfplay._targets([career], 2, network)
    np.testing.assert_allclose(bootstrapped, [30 + later[0], 50 + later[1], 70, 40])


def test_committed_checkpoint_plays() -> None:
    path = pathlib.Path(__file__).parents[1] / mcts_selfplay.CHECKPOINT
    state = _decision_state()
    bot = mcts_selfplay.load_bot(path, max_simulations=20)
    assert bot.predict(state.clone()).action in state.legal_actions()


def test_training_writes_a_loadable_checkpoint(tmp_path: pathlib.Path) -> None:
    repo = pathlib.Path(__file__).parents[1]
    config = dataclasses.replace(
        mcts_selfplay.CONFIG,
        rounds=2,
        careers_per_round=2,
        max_simulations=3,
        inner_rounds=1,
        epochs=1,
        first_epochs=1,
    )
    path = tmp_path / "selfplay.pt"
    mcts_selfplay.train(
        checkpoint=path,
        dqn_checkpoint=repo / "dqn_checkpoint.pt",
        config=config,
        processes=2,
    )
    state = _decision_state()
    bot = mcts_selfplay.load_bot(path, max_simulations=5)
    assert bot.predict(state.clone()).action in state.legal_actions()
