"""Tests for the MCTS bots."""

import dataclasses

import numpy as np
import pytest
from open_spiel.python.algorithms import mcts as openspiel_mcts

from umamusime.actions import TRAINING_FOR_STAT
from umamusime.bots.base import advance_chance
from umamusime.bots.mcts import MCTSBot, search_prediction
from umamusime.bots.mcts_sampled_futures import SampledFuturesMCTSBot
from umamusime.calendar import MAX_TURNS
from umamusime.game import UmaGame
from umamusime.state import UmaState

SEED = 7
TRAIN_SPEED = TRAINING_FOR_STAT["speed"]
# Small searches keep the test fast while still expanding placement
# chance nodes past the first decision.
SEARCH = {"max_simulations": 30, "n_rollouts": 2}


def _decision_state(game: UmaGame, turns: int) -> UmaState:
    state = game.new_initial_state()
    rng = np.random.RandomState(SEED)
    advance_chance(state, rng)
    for _ in range(turns):
        state.apply_action(state.legal_actions()[0])
        advance_chance(state, rng)
    return state


def test_mcts_is_repeatable_for_a_seed() -> None:
    game = UmaGame()
    state = _decision_state(game, turns=5)
    other = _decision_state(game, turns=12)

    def predict(target: UmaState, seed: int):
        bot = MCTSBot(random_state=np.random.RandomState(seed), **SEARCH)
        return bot.predict(target.clone())

    first = predict(state, SEED)
    # Unrelated searches in between must not change a later seeded search.
    for seed in range(3):
        predict(other, seed)
    assert predict(state, SEED) == first
    assert predict(state, SEED) == first


@pytest.mark.parametrize("bot_class", [MCTSBot, SampledFuturesMCTSBot])
def test_last_turn_takes_a_risky_training_worth_more(bot_class) -> None:
    game = UmaGame()
    snapshot = _decision_state(game, turns=0).to_snapshot()
    # Every card on speed makes it worth far more than its small fail chance,
    # while the other actions end the career with a certain score.
    state = UmaState.from_snapshot(
        game,
        dataclasses.replace(
            snapshot,
            turn=MAX_TURNS - 1,
            energy=50,
            facility_uses=(15, 15, 6, 0, 9),
            cards=tuple(
                card._replace(placement=TRAIN_SPEED) for card in snapshot.cards
            ),
        ),
    )
    assert 0.0 < state.failure_probability(TRAIN_SPEED) < 0.1

    bot = bot_class(random_state=np.random.RandomState(SEED), **SEARCH)
    prediction = bot.predict(state)
    value = prediction.values["value"]
    assert max(value, key=value.__getitem__) == TRAIN_SPEED
    assert prediction.action == TRAIN_SPEED


def _root(*children: tuple[int, float, bool]) -> openspiel_mcts.SearchNode:
    """A searched root with one (visits, value, proven) child per action."""
    root = openspiel_mcts.SearchNode(None, 0, 1)
    for action, (visits, value, proven) in enumerate(children):
        child = openspiel_mcts.SearchNode(action, 0, 1)
        child.explore_count = visits
        child.total_reward = visits * value
        child.outcome = [value] if proven else None
        root.children.append(child)
    return root


@pytest.mark.parametrize(
    ("children", "expected"),
    [
        # Nothing proven: most visits, even over a higher value.
        ([(90, 100.0, False), (10, 110.0, False)], 0),
        # The most visited action loses to a better proven one.
        ([(90, 100.0, False), (1, 110.0, True), (1, 105.0, True)], 1),
        # A proven score does not beat a more valuable unproven action.
        ([(90, 100.0, False), (1, 50.0, True)], 0),
        # A barely visited action's lucky value is ignored.
        ([(90, 100.0, False), (2, 150.0, False), (1, 50.0, True)], 0),
        # Unvisited actions have no value to compare.
        ([(0, 0.0, False), (1, 50.0, True)], 1),
        # Everything proven: best score.
        ([(1, 50.0, True), (1, 60.0, True)], 1),
    ],
)
def test_final_choice(children, expected) -> None:
    assert search_prediction(_root(*children)).action == expected
