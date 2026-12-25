"""Tests that UmaState.observation_tensor() matches OpenSpiel's own method."""

import numpy as np
import pyspiel
import pytest

from umamusime.bots.base import advance_chance
from umamusime.bots.random_bot import RandomBot
from umamusime.game import UmaGame
from umamusime.observer import UmaObserver

SEED = 2024


def test_matches_openspiel_through_a_career() -> None:
    state = UmaGame().new_initial_state()
    rng = np.random.RandomState(SEED)
    bot = RandomBot(np.random.RandomState(SEED + 1))
    # Given a player, chance and terminal states can be observed too.
    assert state.observation_tensor(0) == pyspiel.State.observation_tensor(state, 0)
    advance_chance(state, rng)
    decisions = 0
    while not state.is_terminal():
        expected = pyspiel.State.observation_tensor(state)
        assert state.observation_tensor() == expected
        assert state.observation_tensor(0) == expected
        state.apply_action(bot.predict(state).action)
        advance_chance(state, rng)
        decisions += 1
    assert decisions > 10
    assert state.observation_tensor(0) == pyspiel.State.observation_tensor(state, 0)


def test_no_player_to_observe_still_raises() -> None:
    state = UmaGame().new_initial_state()
    assert state.is_chance_node()
    with pytest.raises(pyspiel.SpielError):
        state.observation_tensor()
    with pytest.raises(pyspiel.SpielError):
        state.observation_tensor(1)


def test_observes_once_per_call(monkeypatch: pytest.MonkeyPatch) -> None:
    state = UmaGame().new_initial_state()
    calls = []
    set_from = UmaObserver.set_from

    def counted(self, state, player):
        calls.append(state)
        set_from(self, state, player)

    monkeypatch.setattr(UmaObserver, "set_from", counted)
    state.observation_tensor(0)
    assert calls == [state]
