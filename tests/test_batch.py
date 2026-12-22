"""Tests that BatchModel plays by the same rules as UmaState."""

import dataclasses
import itertools

import numpy as np
import pytest
import torch

from umamusime.actions import NUM_ACTIONS, NUM_CARDS, Phase
from umamusime.batch import NUM_COLUMNS, NUM_FACILITIES, NUM_SUBSETS, BatchModel
from umamusime.bots.base import advance_chance
from umamusime.calendar import MAX_TURNS
from umamusime.cards import DEFAULT_DECK, SupportCard
from umamusime.game import UmaGame
from umamusime.races import DEFAULT_RACES, CareerRace
from umamusime.state import CardState, StateSnapshot, UmaState

SEED = 3041772219

# Two recovery cards, no stat bonuses in common with the default deck.
_OTHER_DECK = (
    *DEFAULT_DECK[:4],
    SupportCard("Guts", "guts", friendship_bonus=20, stat_bonus={"guts": 2}),
    SupportCard("Wit", "wit", friendship_bonus=10, wit_friendship_recovery=3),
)
_OTHER_GAME = {
    "params": {"inspiration_speed": 20, "power_growth": 0.3},
    "cards": _OTHER_DECK,
    "races": (CareerRace(3, "Early", 100, 100), CareerRace(60, "Late", 400, 200)),
}


def _random_decision(
    game: UmaGame, turns: tuple[int, ...], rng: np.random.RandomState
) -> UmaState:
    return UmaState.from_snapshot(
        game,
        StateSnapshot(
            turn=int(rng.choice(turns)),
            stats=tuple(rng.randint(0, 1201, 6).tolist()),
            energy=int(rng.randint(0, 101)),
            facility_uses=tuple(rng.randint(0, 24, 5).tolist()),
            cards=tuple(
                CardState(int(rng.randint(0, 21)) * 5, int(rng.randint(0, 6)))
                for _ in range(NUM_CARDS)
            ),
        ),
    )


@pytest.mark.parametrize("overrides", [{}, _OTHER_GAME], ids=["default", "custom"])
def test_steps_match_uma_state(overrides: dict) -> None:
    game = UmaGame(**overrides)
    model = BatchModel(game)
    rng = np.random.RandomState(SEED)
    state = game.new_initial_state()
    advance_chance(state, rng)
    for step in range(1500):
        # Mostly whole careers, plus scattered states that random careers miss.
        if state.is_terminal() or step % 3 == 0:
            state = _random_decision(game, model.decision_turns, rng)
        turn, score, row = state.turn, state.returns()[0], model.row(state)
        points = state.stats[5]
        action = int(rng.randint(NUM_ACTIONS))
        actions = torch.tensor([action], dtype=torch.int32)
        placements = torch.tensor([[card.placement for card in state.card_states]])
        subsets = model.subsets(placements)[:, action]
        chance = state.failure_probability(action)
        assert model.failure_chance(turn, row, actions, subsets).item() == (
            pytest.approx(chance)
        )
        gains = model.training_gains(turn, row, actions, subsets)
        assert tuple(gains[0].tolist()) == state.training_gains(action)

        state.apply_action(action)
        success = chance < 1
        if state._phase == Phase.RESULT:
            success = bool(rng.randint(2))
            state.apply_action(int(success))
        after, reward, alive, skill_points = model.step(
            turn, row, actions, subsets, torch.tensor([success])
        )
        assert reward.item() == pytest.approx(state.returns()[0] - score, abs=1e-2)
        assert points + skill_points.item() == state.stats[5]
        assert alive.item() == (not state.ended_by_race_fail())
        if not state.is_terminal():
            assert model.next_turn[turn] == state.turn
            assert torch.equal(after, model.row(state))
        elif alive.item():
            assert model.next_turn[turn] == MAX_TURNS
        advance_chance(state, rng)


@pytest.mark.parametrize("overrides", [{}, _OTHER_GAME], ids=["default", "custom"])
def test_observations_match_uma_state(overrides: dict) -> None:
    game = UmaGame(**overrides)
    model = BatchModel(game)
    rng = np.random.RandomState(SEED)
    for turn in model.decision_turns:
        states = [_random_decision(game, (turn,), rng) for _ in range(20)]
        observations = model.observations(
            turn,
            torch.cat([model.row(state) for state in states]),
            torch.tensor([state.stats[5] for state in states]),
            torch.tensor([[c.placement for c in s.card_states] for s in states]),
        )
        expected = torch.tensor([state.observation_tensor() for state in states])
        assert torch.equal(observations, expected), f"turn {turn}"


def test_sampled_placements_follow_the_probabilities() -> None:
    model = BatchModel(UmaGame())
    count = 50_000
    placements = model.sample_placements(count, torch.Generator().manual_seed(SEED))
    shares = torch.stack([(placements == o).float().mean(0) for o in range(6)], dim=1)
    # Five standard errors of the largest share.
    assert (shares - model.placement_probabilities).abs().max() < 5 * 0.5 / count**0.5


def test_gates_can_be_ignored() -> None:
    model = BatchModel(UmaGame())
    rows = torch.zeros((1, NUM_COLUMNS), dtype=torch.int32)
    rest = torch.zeros(1, dtype=torch.int32)
    success = torch.ones(1, dtype=torch.bool)
    last_before_debut = DEFAULT_RACES[0].turn - 1
    for gates in (True, False):
        step = model.step(last_before_debut, rows, rest, rest, success, gates=gates)
        assert step.alive.item() is not gates


def test_expected_best_is_the_mean_over_every_layout() -> None:
    model = BatchModel(UmaGame())
    generator = torch.Generator().manual_seed(SEED)
    rest = 60 + 40 * torch.rand(3, generator=generator)
    trained = 100 * torch.rand(NUM_FACILITIES, NUM_SUBSETS, 3, generator=generator)
    layouts = torch.tensor(list(itertools.product(range(6), repeat=NUM_CARDS)))
    probabilities = (
        model.placement_probabilities.double()[torch.arange(NUM_CARDS), layouts]
    ).prod(1)
    assert probabilities.sum().item() == pytest.approx(1.0)
    subsets = model.subsets(layouts).long()
    values = torch.stack(
        [trained[action - 1, subsets[:, action]] for action in range(1, NUM_ACTIONS)]
    )
    best = torch.maximum(values.amax(0), rest).double()
    # Rounding depends on how many threads add up the float32 layouts.
    torch.testing.assert_close(
        model.expected_best(rest, trained),
        (probabilities @ best).float(),
        rtol=1e-5,
        atol=1e-3,
    )


def test_fingerprint_follows_the_rules() -> None:
    original = BatchModel(UmaGame()).fingerprint()
    assert BatchModel(UmaGame()).fingerprint() == original
    stronger = dataclasses.replace(DEFAULT_DECK[0], friendship_bonus=40)
    for changed in (
        UmaGame(cards=(stronger, *DEFAULT_DECK[1:])),
        UmaGame(races=DEFAULT_RACES[:-1]),
        UmaGame({"initial_speed": 97}),
    ):
        assert BatchModel(changed).fingerprint() != original
