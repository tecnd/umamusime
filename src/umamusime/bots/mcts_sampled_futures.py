"""MCTS that searches each decision on one sampled future of placements.

At every decision the bot rolls every support card's placement for every
later turn from its own search RNG, then runs OpenSpiel MCTS on a clone that
uses those placements instead of placement chance nodes. The current turn's
real placements are kept, and fail/success rolls stay chance nodes. Removing
the six placement chance nodes per turn lets the tree reach later decisions
and makes rollouts cheaper. See docs/mcts-sampled-futures-tuning.md.
"""

import numpy as np
from open_spiel.python.algorithms import mcts as openspiel_mcts

from ..calendar import MAX_TURNS
from ..game import UmaGame
from ..rng import split_rngs
from ..state import FuturePlacements, UmaState
from . import base
from .mcts import FastRolloutEvaluator, _TerminalView

# One sampled future per decision, 300 simulations, and 10 rollouts per leaf:
# on the 48 paired seeds of docs/mcts-tuning.md that beat the shipped MCTS
# bot by +1568 ± 236 and passed Kikuka Sho in 43 of 48 careers. About 51s
# per game. uct_c was not re-tuned. See docs/mcts-sampled-futures-tuning.md.
UCT_C = 200.0
MAX_SIMULATIONS = 300
N_ROLLOUTS = 10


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


class SampledFuturesMCTSBot:
    """MCTS on one freshly sampled placement future per decision."""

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
        self._random_state = random_state or np.random.RandomState()
        self._evaluator = FastRolloutEvaluator(
            n_rollouts=n_rollouts,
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

    def predict(self, state: UmaState) -> int:
        bot = self._get_bot(state)
        future = sample_future_placements(state.get_game(), self._random_state)
        return int(bot.step(state.with_future_placements(future)))


def play(
    *,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = SampledFuturesMCTSBot(random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    base.print_result(play())


if __name__ == "__main__":
    main()
