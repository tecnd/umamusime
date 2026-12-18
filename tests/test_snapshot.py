"""Tests for rebuilding states from StateSnapshot."""

import json

import numpy as np
import pytest

from umamusime.bots.base import advance_chance
from umamusime.bots.random_bot import RandomBot
from umamusime.game import UmaGame
from umamusime.state import StateSnapshot, UmaState

SEED = 2024


def _rebuild(game: UmaGame, state: UmaState) -> UmaState:
    data = json.loads(json.dumps(state.to_snapshot().to_dict()))
    return UmaState.from_snapshot(game, StateSnapshot.from_dict(data))


def test_snapshot_round_trip_matches_played_state() -> None:
    game = UmaGame()
    state = game.new_initial_state()
    career_rng = np.random.RandomState(SEED)
    bot = RandomBot(np.random.RandomState(SEED + 1))
    advance_chance(state, career_rng)

    decisions = 0
    while not state.is_terminal():
        rebuilt = _rebuild(game, state)
        assert rebuilt.to_snapshot() == state.to_snapshot()
        assert rebuilt.current_player() == state.current_player() == 0
        assert rebuilt.legal_actions() == state.legal_actions()
        assert rebuilt.observation_tensor() == state.observation_tensor()
        # Played scores accumulate per turn; rebuilt ones are summed at once.
        assert rebuilt.returns() == pytest.approx(state.returns())
        # The snapshot drops only the "Failed!" display line.
        assert str(rebuilt) == str(state).removeprefix("Failed!\n")

        # Both states play the same action and chance outcomes identically.
        action = bot.predict(state).action
        rebuilt_rng = np.random.RandomState()
        rebuilt_rng.set_state(career_rng.get_state())
        state.apply_action(action)
        advance_chance(state, career_rng)
        rebuilt.apply_action(action)
        advance_chance(rebuilt, rebuilt_rng)
        assert rebuilt.to_snapshot() == state.to_snapshot()
        assert rebuilt.returns() == pytest.approx(state.returns())
        assert rebuilt.is_terminal() == state.is_terminal()
        decisions += 1

    assert decisions > 10
