from __future__ import annotations

import dataclasses
from collections.abc import Mapping
from typing import Protocol

import numpy as np
from open_spiel.python.algorithms import mcts as openspiel_mcts

from ..game import UmaGame
from ..rng import split_rngs
from ..state import UmaState


@dataclasses.dataclass(frozen=True)
class Explanation:
    """A bot's chosen action plus the per-action numbers behind it.

    `values` maps a metric name (e.g. "visits", "value", "q") to that
    metric for each action it covers.
    """

    action: int
    values: Mapping[str, Mapping[int, float]] = dataclasses.field(default_factory=dict)


class Bot(Protocol):
    def predict(self, state: UmaState) -> int: ...

    def explain(self, state: UmaState) -> Explanation: ...


def explain_search(root: openspiel_mcts.SearchNode) -> Explanation:
    """Explanation of an OpenSpiel MCTS root: visit counts and mean values.

    Picks the same action as MCTSBot.step, which takes root.best_child().
    """
    return Explanation(
        action=int(root.best_child().action),
        values={
            "visits": {
                int(child.action): float(child.explore_count) for child in root.children
            },
            "value": {
                int(child.action): child.total_reward / child.explore_count
                for child in root.children
                if child.explore_count
            },
        },
    )


@dataclasses.dataclass(frozen=True)
class PlayResult:
    state: UmaState
    actions: tuple[int, ...]
    interrupted: bool = False


def advance_chance(state: UmaState, rng: np.random.RandomState) -> None:
    """Resolve chance nodes in place until a decision or terminal node is reached."""
    while not state.is_terminal() and state.is_chance_node():
        outcomes, probs = zip(*state.chance_outcomes())
        state.apply_action(int(rng.choice(outcomes, p=probs)))


def play(
    bot: Bot,
    *,
    game: UmaGame | None = None,
    seed: int | None = None,
    catch_interrupt: bool = False,
) -> PlayResult:
    game = game or UmaGame()
    state: UmaState = game.new_initial_state()
    env_rng = (
        split_rngs(seed).career_rng if seed is not None else np.random.RandomState()
    )
    actions: list[int] = []

    try:
        advance_chance(state, env_rng)
        while not state.is_terminal():
            action = bot.predict(state.clone())
            if action not in state.legal_actions():
                raise ValueError(
                    f"Illegal action {action}; legal: {state.legal_actions()}"
                )
            actions.append(action)
            state.apply_action(action)
            advance_chance(state, env_rng)
    except KeyboardInterrupt:
        if not catch_interrupt:
            raise
        print("\nInterrupted — exiting.")
        print(state)
        print(f"Returns so far: {state.returns()}")
        return PlayResult(state=state, actions=tuple(actions), interrupted=True)

    return PlayResult(state=state, actions=tuple(actions))


def print_result(result: PlayResult) -> None:
    """Print a finished career's actions, final state, and returns."""
    state = result.state
    print(
        "Actions: "
        + ", ".join(state.action_to_string(0, action) for action in result.actions)
    )
    print(state)
    print(f"Returns: {state.returns()}")
