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
from ..rng import sample_outcome, split_rngs
from ..state import FuturePlacements, UmaState
from . import base
from .mcts import FastRolloutEvaluator, _TerminalView, explain_search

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
    return FuturePlacements(
        [sample_outcome(outcomes, random_state) for outcomes in game.placement_outcomes]
        for _ in range(MAX_TURNS)
    )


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
        return self.explain(state).action

    def explain(self, state: UmaState) -> base.Explanation:
        bot = self._get_bot(state)
        future = sample_future_placements(state.get_game(), self._random_state)
        root = bot.mcts_search(state.with_future_placements(future))
        return explain_search(root)


def play(
    *,
    seed: int | None = 42,
    game: UmaGame | None = None,
) -> base.PlayResult:
    search_rng = split_rngs(seed).bot_rng if seed is not None else None
    bot = SampledFuturesMCTSBot(random_state=search_rng)
    return base.play(bot, game=game, seed=seed)


def main() -> None:
    args = base.parse_play_args(
        "Play one career with the sampled-futures MCTS bot.", default_seed=42
    )
    result = play(seed=args.seed)
    base.print_result(result)
    base.write_trace(result, args.trace)


if __name__ == "__main__":
    main()
