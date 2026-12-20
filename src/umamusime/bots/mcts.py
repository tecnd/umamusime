import numpy as np
import pyspiel
from open_spiel.python.algorithms import mcts as openspiel_mcts

from ..game import TERMINAL_GAME_TYPE, UmaGame
from ..rng import sample_outcome, split_rngs
from ..state import UmaState
from . import base

# Full-career random rollouts, uct_c=200, 100 simulations, and 15 rollouts:
# on 96 paired seeds that beat a 6-turn cutoff by +1981 ± 358 (12 finished
# careers versus 1) and beat uct_c=2 by +1238 ± 452. About 42s per game
# (max 62s on those seeds). uct_c=400 did not beat 200. See docs/mcts-tuning.md.
UCT_C = 200.0
MAX_SIMULATIONS = 100
N_ROLLOUTS = 15


class _TerminalView:
    """Presents a game to OpenSpiel's MCTSBot as terminal-reward.

    MCTSBot only checks get_type() and reads max_utility(); the search runs on
    the real state, whose rewards() are never consulted.
    """

    def __init__(self, game: UmaGame) -> None:
        self._game = game

    def get_type(self) -> pyspiel.GameType:
        return TERMINAL_GAME_TYPE

    def __getattr__(self, name: str):
        return getattr(self._game, name)


class FastRolloutEvaluator(openspiel_mcts.RandomRolloutEvaluator):
    """Random rollouts to a terminal state, without numpy's `choice(p=...)`.

    Chance nodes use `sample_outcome`, which skips `choice`'s per-call
    validation. With eight chance nodes a turn that cost dominates the
    search. The rollout policy is unchanged.
    """

    def evaluate(self, state):
        random_sample = self._random_state.random_sample
        total = 0.0
        for _ in range(self.n_rollouts):
            working_state = state.clone()
            while not working_state.is_terminal():
                if working_state.is_chance_node():
                    action = sample_outcome(
                        working_state.chance_outcomes(), self._random_state
                    )
                else:
                    legal_actions = working_state.legal_actions()
                    action = legal_actions[int(random_sample() * len(legal_actions))]
                working_state.apply_action(action)
            total += working_state.returns()[0]
        return [total / self.n_rollouts]


def _mean_value(node: openspiel_mcts.SearchNode) -> float:
    return node.total_reward / node.explore_count


def _choose_child(root: openspiel_mcts.SearchNode) -> openspiel_mcts.SearchNode:
    """The most visited child, unless a proven child has a higher value.

    OpenSpiel's best_child() ranks any child with a proven positive outcome
    above every unproven one, which suits win/loss games. Scores here are
    always positive, so on the last turn, or before a race that ends the
    career, it would take any action with a certain final score over a better
    one with a small fail chance. Proven children stop being
    visited, so they are compared by value instead of visits.
    """
    visited = [child for child in root.children if child.explore_count]
    proven = [child for child in visited if child.outcome is not None]
    unproven = [child for child in visited if child.outcome is None]
    candidates = []
    if unproven:
        candidates.append(
            max(unproven, key=lambda c: (c.explore_count, c.total_reward))
        )
    if proven:
        candidates.append(max(proven, key=_mean_value))
    return max(candidates, key=_mean_value)


def search_prediction(root: openspiel_mcts.SearchNode) -> base.Prediction:
    """Prediction from an OpenSpiel MCTS root: visit counts and mean values.

    The choice differs from MCTSBot.step; see _choose_child.
    """
    return base.Prediction(
        action=int(_choose_child(root).action),
        values={
            "visits": {
                int(child.action): float(child.explore_count) for child in root.children
            },
            "value": {
                int(child.action): _mean_value(child)
                for child in root.children
                if child.explore_count
            },
        },
    )


class MCTSBot:
    """MCTS player implementing the Umamusime Bot protocol."""

    def __init__(
        self,
        *,
        uct_c: float = UCT_C,
        max_simulations: int = MAX_SIMULATIONS,
        n_rollouts: int = N_ROLLOUTS,
        random_state: np.random.RandomState | None = None,
    ) -> None:
        self._uct_c = uct_c
        self._max_simulations = max_simulations
        self._n_rollouts = n_rollouts
        self._random_state = random_state or np.random.RandomState()
        self._evaluator = FastRolloutEvaluator(
            n_rollouts=self._n_rollouts,
            random_state=self._random_state,
        )
        self._bot: openspiel_mcts.MCTSBot | None = None
        self._game: UmaGame | None = None

    def _get_bot(self, state: UmaState) -> openspiel_mcts.MCTSBot:
        game = state.get_game()
        if self._bot is None or game is not self._game:
            self._bot = openspiel_mcts.MCTSBot(
                _TerminalView(game),
                uct_c=self._uct_c,
                max_simulations=self._max_simulations,
                evaluator=self._evaluator,
                random_state=self._random_state,
            )
            self._game = game
        return self._bot

    def predict(self, state: UmaState) -> base.Prediction:
        # Same search as MCTSBot.step, keeping the root for our own choice.
        return search_prediction(self._get_bot(state).mcts_search(state))


def play(
    *,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = MCTSBot(random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    args = base.parse_play_args("Play one career with the MCTS bot.", default_seed=42)
    result = play(seed=args.seed)
    base.print_result(result)
    base.write_trace(result, args.trace)


if __name__ == "__main__":
    main()
