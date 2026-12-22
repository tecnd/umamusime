"""Tests for the self-play search bot and its training."""

import dataclasses
import pathlib

import numpy as np
import pytest
import torch
from open_spiel.python.pytorch import dqn as openspiel_dqn

from umamusime.batch import BatchModel
from umamusime.bots import mcts_selfplay
from umamusime.bots.base import advance_chance
from umamusime.bots.mcts_selfplay import (
    MCTSSelfPlayBot,
    ValueNetwork,
    _BatchSearch,
    _play_careers,
)
from umamusime.calendar import MAX_TURNS
from umamusime.game import UmaGame
from umamusime.scoring import MAX_STAT, SKILL_POINT_WEIGHT, stat_score
from umamusime.state import CardState, StateSnapshot, UmaState

SEED = 7
BOT_SEARCHES = 30


def _decision_state() -> UmaState:
    state = UmaGame().new_initial_state()
    advance_chance(state, np.random.RandomState(SEED))
    return state


def _bot(**kwargs) -> MCTSSelfPlayBot:
    """The committed networks in a search bot."""
    path = pathlib.Path(__file__).parents[1] / mcts_selfplay.CHECKPOINT
    return mcts_selfplay.load_bot(path, **kwargs)


def _value_network() -> ValueNetwork:
    path = pathlib.Path(__file__).parents[1] / mcts_selfplay.CHECKPOINT
    network = ValueNetwork(_bot()._network)
    network.load_state_dict(torch.load(path)["value_network"])
    return network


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


def _batch_search(
    model: BatchModel, value_network: ValueNetwork | None, simulations: int
) -> _BatchSearch:
    return _BatchSearch(
        model,
        _bot()._network,
        value_network,
        max_simulations=simulations,
        generator=torch.Generator().manual_seed(SEED),
    )


def _tired_state(turn: int, stamina: int) -> UmaState:
    """A state where failures are likely, set by hand."""
    placements = (1, 1, 2, 5, 0, 4)
    snapshot = StateSnapshot(
        turn=turn,
        stats=(560, stamina, 330, 250, 250, 150),
        energy=38,
        facility_uses=(9, 6, 5, 2, 4),
        cards=tuple(CardState(70 + 5 * p, p) for p in placements),
    )
    return UmaState.from_snapshot(UmaGame(), snapshot)


@pytest.mark.parametrize("use_value", [True, False], ids=["V", "DQN only"])
@pytest.mark.parametrize("case", ["mid-career", "race needs stamina", "last turn"])
def test_batched_search_matches_the_bot(use_value: bool, case: str) -> None:
    """Many batched searches of one state average out to many of the bot's."""
    model = BatchModel(UmaGame())
    if case == "race needs stamina":
        # Only a stamina training that succeeds keeps the career going.
        race = max(model.game.races, key=lambda race: race.min_stamina)
        turn = max(t for t in model.decision_turns if t < race.turn)
        state = _tired_state(turn, race.min_stamina - 10)
    else:
        turn = model.decision_turns[-1] if case == "last turn" else 44
        state = _tired_state(turn, 580)
    rng = np.random.RandomState(SEED)
    bot = _bot(max_simulations=100, random_state=rng)
    value_network = _value_network() if use_value else None
    if not use_value:
        bot._v = None

    score = state.returns()[0]
    roots = [bot.search(state) for _ in range(BOT_SEARCHES)]
    visits = np.array([root.visits for root in roots])
    totals = np.array([root.totals for root in roots]) - visits * score

    rows = model.row(state).repeat(400, 1)
    points = torch.full((400,), state.stats[5])
    placements = torch.tensor([[c.placement for c in state.card_states]])
    placements = placements.repeat(400, 1)
    with torch.inference_mode():
        batch_visits, batch_values = _batch_search(model, value_network, 100).visits(
            state.turn,
            rows,
            points,
            model.subsets(placements),
            model.observations(state.turn, rows, points, placements),
        )
    assert (batch_visits.sum(1) == 100).all()
    batch_totals = torch.where(batch_visits > 0, batch_visits * batch_values, 0.0)
    for single, batched in (
        (visits, batch_visits.numpy()),
        (totals, batch_totals.numpy()),
    ):
        gap = np.abs(single.mean(0) - batched.mean(0))
        # The spread across batched searches, which there are more of.
        error = batched.std(0) * (1 / len(single) + 1 / len(batched)) ** 0.5
        # A rarely tried action may show no spread at all; allow it a visit in 20.
        slack = 0.05 * np.maximum(1.0, np.abs(batched).max(0) / 100)
        assert (gap < 5 * error + slack).all(), (gap, error)


def test_batched_careers_are_consistent() -> None:
    model = BatchModel(UmaGame())
    search = _batch_search(model, _value_network(), 10)
    with torch.inference_mode():
        careers = _play_careers(model, search, 30, explore=10, seed=SEED)
    assert len(careers) == 30
    assert len({career.final_score for career in careers}) > 20
    for career in careers:
        turns = np.round(career.observations[:, 0] * MAX_TURNS).astype(int)
        assert tuple(turns) == model.decision_turns[: len(turns)]
        # A career that passes every race makes every decision.
        assert not career.finished or len(turns) == len(model.decision_turns)
        # The score so far is what the observed stats are worth.
        stats = np.round(career.observations[:, 1:6] * MAX_STAT).astype(int)
        points = np.round(
            career.observations[:, 6] * model.game.skill_point_obs_scale
        ).astype(int)
        worth = [
            sum(map(stat_score, s)) + p * SKILL_POINT_WEIGHT
            for s, p in zip(stats.tolist(), points.tolist())
        ]
        np.testing.assert_allclose(career.scores, worth, atol=0.01)


def test_tasks_cover_the_round_with_distinct_seeds() -> None:
    size = mcts_selfplay._CAREERS_PER_TASK
    for careers in (1, size, 2 * size + 3):
        tasks = mcts_selfplay._tasks(careers, np.random.SeedSequence(SEED))
        assert sum(count for _, count in tasks) == careers
        assert max(count for _, count in tasks) <= size
        assert len({seed for seed, _ in tasks}) == len(tasks)
