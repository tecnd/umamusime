"""Tests for the MCTS bots."""

import numpy as np

from umamusime.bots.base import advance_chance
from umamusime.bots.mcts import MCTSBot
from umamusime.game import UmaGame
from umamusime.state import UmaState

SEED = 7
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

    def explain(target: UmaState, seed: int):
        bot = MCTSBot(random_state=np.random.RandomState(seed), **SEARCH)
        return bot.explain(target.clone())

    first = explain(state, SEED)
    # Unrelated searches in between must not change a later seeded search.
    for seed in range(3):
        explain(other, seed)
    assert explain(state, SEED) == first
    assert explain(state, SEED) == first
