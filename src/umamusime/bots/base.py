from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
from collections.abc import Mapping
from typing import Any, Protocol

import numpy as np
from open_spiel.python.algorithms import mcts as openspiel_mcts

from ..actions import ACTION_NAMES
from ..game import UmaGame
from ..rng import split_rngs
from ..state import StateSnapshot, UmaState


@dataclasses.dataclass(frozen=True)
class Explanation:
    """A bot's chosen action plus the per-action numbers behind it.

    `values` maps a metric name (e.g. "visits", "value", "q") to that
    metric for each action it covers.
    """

    action: int
    values: Mapping[str, Mapping[int, float]] = dataclasses.field(default_factory=dict)


def values_to_dict(explanation: Explanation) -> dict[str, dict[str, float]]:
    """Per-action values keyed by action name, in action order, for JSON."""
    return {
        metric: {
            ACTION_NAMES[action]: by_action[action] for action in sorted(by_action)
        }
        for metric, by_action in explanation.values.items()
    }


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
class Decision:
    """One decision of a career: the state the bot saw and its explanation."""

    snapshot: StateSnapshot
    explanation: Explanation

    def to_dict(self) -> dict[str, Any]:
        action = self.explanation.action
        return {
            "snapshot": self.snapshot.to_dict(),
            "action": action,
            "action_name": ACTION_NAMES[action],
            "values": values_to_dict(self.explanation),
        }


@dataclasses.dataclass(frozen=True)
class PlayResult:
    state: UmaState
    actions: tuple[int, ...]
    interrupted: bool = False
    # Every decision in order; decisions[i].explanation.action == actions[i].
    decisions: tuple[Decision, ...] = ()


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
    decisions: list[Decision] = []

    try:
        advance_chance(state, env_rng)
        while not state.is_terminal():
            # explain() picks what predict() would, with the same RNG use,
            # so recording every decision does not change the career.
            explanation = bot.explain(state.clone())
            action = explanation.action
            if action not in state.legal_actions():
                raise ValueError(
                    f"Illegal action {action}; legal: {state.legal_actions()}"
                )
            actions.append(action)
            decisions.append(Decision(state.to_snapshot(), explanation))
            state.apply_action(action)
            advance_chance(state, env_rng)
    except KeyboardInterrupt:
        if not catch_interrupt:
            raise
        print("\nInterrupted — exiting.")
        print(state)
        print(f"Returns so far: {state.returns()}")
        return PlayResult(
            state=state,
            actions=tuple(actions),
            interrupted=True,
            decisions=tuple(decisions),
        )

    return PlayResult(state=state, actions=tuple(actions), decisions=tuple(decisions))


def print_result(result: PlayResult) -> None:
    """Print a finished career's actions, final state, and returns."""
    state = result.state
    print(
        "Actions: "
        + ", ".join(state.action_to_string(0, action) for action in result.actions)
    )
    print(state)
    print(f"Returns: {state.returns()}")


@dataclasses.dataclass(frozen=True)
class PlayArgs:
    seed: int | None
    trace: pathlib.Path | None


def parse_play_args(description: str, *, default_seed: int | None) -> PlayArgs:
    """Command-line options shared by every bot module's main()."""
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument(
        "--seed",
        type=int,
        default=default_seed,
        help=f"career and search seed (default: {'unseeded' if default_seed is None else default_seed})",
    )
    parser.add_argument(
        "--trace",
        type=pathlib.Path,
        help="write one JSON line per decision: snapshot, action, and values",
    )
    args = parser.parse_args()
    return PlayArgs(seed=args.seed, trace=args.trace)


def write_trace(result: PlayResult, path: pathlib.Path | None) -> None:
    """Write result.decisions as JSON lines to path; does nothing for None.

    Each line is {"decision": i, "snapshot": ..., "action": ...,
    "action_name": ..., "values": {...}}; a snapshot can be fed straight
    to `umamusime-sandbox explain`.
    """
    if path is None:
        return
    with path.open("w") as file:
        for index, decision in enumerate(result.decisions):
            file.write(json.dumps({"decision": index, **decision.to_dict()}) + "\n")
    print(f"Wrote {len(result.decisions)} decisions to {path}")
