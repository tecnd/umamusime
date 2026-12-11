"""Seed splitting and fast sampling helpers shared by the bots."""

import dataclasses
from collections.abc import Iterable

import numpy as np


@dataclasses.dataclass(frozen=True)
class SplitRngs:
    """Independent career and bot RandomStates spawned from one seed."""

    career_rng: np.random.RandomState
    bot_rng: np.random.RandomState


def split_rngs(seed: int) -> SplitRngs:
    """Return independent career and bot RandomStates from SeedSequence.spawn(2)."""
    env_ss, bot_ss = np.random.SeedSequence(seed).spawn(2)
    return SplitRngs(
        career_rng=np.random.RandomState(np.random.MT19937(env_ss)),
        bot_rng=np.random.RandomState(np.random.MT19937(bot_ss)),
    )


def sample_outcome(
    outcomes: Iterable[tuple[int, float]], random_state: np.random.RandomState
) -> int:
    """Pick one outcome from (outcome, probability) pairs.

    A fast replacement for `random_state.choice(outcomes, p=probabilities)`:
    `choice` validates the distribution on every call, which costs ~5us
    against ~0.3us here. Draws one uniform number and returns the first
    outcome whose running probability total exceeds it. If rounding leaves
    the total just under 1, the last outcome is returned.
    """
    threshold = random_state.random_sample()
    cumulative = 0.0
    outcome = 0
    for outcome, probability in outcomes:
        cumulative += probability
        if threshold < cumulative:
            break
    return outcome
