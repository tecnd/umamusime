import numpy as np
import pyspiel
from open_spiel.python.algorithms import mcts as openspiel_mcts

from ..calendar import MAX_TURNS
from ..game import TERMINAL_GAME_TYPE, UmaGame
from ..rng import split_rngs
from ..state import FuturePlacements, UmaState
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

    `choice` validates the distribution on every call, which costs ~5us per
    chance node against ~0.3us for a cumulative sum. With eight chance nodes a
    turn that dominates the search. The rollout policy is unchanged.
    """

    def evaluate(self, state):
        random_sample = self._random_state.random_sample
        total = 0.0
        for _ in range(self.n_rollouts):
            working_state = state.clone()
            while not working_state.is_terminal():
                if working_state.is_chance_node():
                    threshold = random_sample()
                    cumulative = 0.0
                    for action, probability in working_state.chance_outcomes():
                        cumulative += probability
                        if threshold < cumulative:
                            break
                else:
                    legal_actions = working_state.legal_actions()
                    action = legal_actions[int(random_sample() * len(legal_actions))]
                working_state.apply_action(action)
            total += working_state.returns()[0]
        return [total / self.n_rollouts]


def sample_future_placements(
    game: UmaGame, random_state: np.random.RandomState
) -> FuturePlacements:
    """Roll every card's placement for every turn of a career, independently."""
    draws = random_state.random_sample((MAX_TURNS, len(game.cards)))
    columns = []
    for card_index, outcomes in enumerate(game.placement_outcomes):
        cumulative = np.cumsum([probability for _, probability in outcomes])
        picks = np.searchsorted(cumulative, draws[:, card_index], side="right")
        picks = np.minimum(picks, len(outcomes) - 1)
        columns.append([outcomes[pick][0] for pick in picks])
    return FuturePlacements(zip(*columns))


class MCTSBot:
    """MCTS player implementing the Umamusime Bot protocol."""

    def __init__(
        self,
        *,
        uct_c: float = UCT_C,
        max_simulations: int = MAX_SIMULATIONS,
        n_rollouts: int = N_ROLLOUTS,
        random_state: np.random.RandomState | None = None,
        determinize: bool = False,
        n_futures: int = 1,
    ) -> None:
        """`determinize` searches each decision on one freshly sampled future.

        Later turns' placements are pre-rolled from the search RNG, so the
        tree only branches on actions and fail rolls. The current turn's
        placements are the real ones.
        """
        if n_futures < 1 or (n_futures > 1 and not determinize):
            raise ValueError("n_futures > 1 needs determinize=True")
        self._determinize = determinize
        self._n_futures = n_futures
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
                max_simulations=self._max_simulations // self._n_futures,
                evaluator=self._evaluator,
                random_state=self._random_state,
            )
            self._game = game
        return self._bot

    def predict(self, state: UmaState) -> int:
        bot = self._get_bot(state)
        if not self._determinize:
            return int(bot.step(state))
        game = state.get_game()
        if self._n_futures == 1:
            future = sample_future_placements(game, self._random_state)
            return int(bot.step(state.with_future_placements(future)))
        # Several futures: split the simulations, then pool root visits.
        visits: dict[int, int] = {}
        rewards: dict[int, float] = {}
        for _ in range(self._n_futures):
            future = sample_future_placements(game, self._random_state)
            root = bot.mcts_search(state.with_future_placements(future))
            for child in root.children:
                visits[child.action] = visits.get(child.action, 0) + child.explore_count
                rewards[child.action] = (
                    rewards.get(child.action, 0.0) + child.total_reward
                )
        return max(visits, key=lambda action: (visits[action], rewards[action]))


def play(
    *,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = MCTSBot(random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    base.print_result(play())


if __name__ == "__main__":
    main()
