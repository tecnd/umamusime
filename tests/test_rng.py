"""Tests for the sampling helpers in umamusime.rng."""

import numpy as np

from umamusime.rng import sample_outcome


def test_sample_outcome_matches_probabilities() -> None:
    outcomes = ((3, 0.2), (7, 0.0), (11, 0.8))
    random_state = np.random.RandomState(12345)
    draws = 10_000

    counts = {3: 0, 7: 0, 11: 0}
    for _ in range(draws):
        counts[sample_outcome(outcomes, random_state)] += 1

    assert counts[7] == 0
    assert abs(counts[3] / draws - 0.2) < 0.02
    assert abs(counts[11] / draws - 0.8) < 0.02
