"""Tests for the exact look-ahead bot and its training."""

import dataclasses
import pathlib

import numpy as np
import pytest
import torch

from umamusime.batch import BatchModel
from umamusime.bots import exact_dp
from umamusime.bots.base import advance_chance
from umamusime.bots.exact_dp import ExactDPBot, Planner, ValueFunction
from umamusime.game import UmaGame
from umamusime.races import DEFAULT_RACES
from umamusime.state import CardState, StateSnapshot, UmaState

SEED = 7
REPO = pathlib.Path(__file__).parents[1]


@pytest.fixture(scope="module")
def model() -> BatchModel:
    return BatchModel(UmaGame())


def _value(model: BatchModel) -> ValueFunction:
    torch.manual_seed(SEED)
    return ValueFunction(model, 16)


def _decision_state(energy: int, decisions: int = 0) -> UmaState:
    """A decision with all cards placed; low energy makes failures possible."""
    state = UmaGame().new_initial_state()
    rng = np.random.RandomState(SEED)
    advance_chance(state, rng)
    for _ in range(decisions):
        state.apply_action(0)
        advance_chance(state, rng)
    snapshot = dataclasses.replace(state.to_snapshot(), energy=energy)
    return UmaState.from_snapshot(UmaGame(), snapshot)


def _value_by_hand(value: ValueFunction, state: UmaState) -> float:
    """V at a state whose placements are not rolled yet, through UmaState."""
    if state.is_terminal():
        return state.returns()[0]
    row = value.model.row(state)
    return state.returns()[0] + value(state.turn, row).item()


@pytest.mark.parametrize("energy", [100, 30, 0])
def test_one_turn_look_ahead_averages_over_the_fail_roll(
    model: BatchModel, energy: int
) -> None:
    value = _value(model)
    state = _decision_state(energy)
    prediction = ExactDPBot(value, lookahead=1).predict(state.clone())
    for action in state.legal_actions():
        after = state.clone()
        after.apply_action(action)
        if after.turn > state.turn:
            expected = _value_by_hand(value, after)
        else:
            expected = 0.0
            for outcome, probability in after.chance_outcomes():
                result = after.clone()
                result.apply_action(outcome)
                expected += probability * _value_by_hand(value, result)
        assert prediction.values["value"][action] == pytest.approx(expected, abs=0.05)
    values = prediction.values["value"]
    assert prediction.action == max(values, key=lambda action: values[action])


@pytest.mark.parametrize("energy", [100, 20])
def test_deeper_look_ahead_matches_sampled_placements(
    model: BatchModel, energy: int
) -> None:
    """An exact backup is the mean best action value over sampled layouts."""
    value = _value(model)
    planner = Planner(model, value)
    state = _decision_state(energy)
    row = model.row(state)
    count = 20_000
    generator = torch.Generator().manual_seed(SEED)
    placements = torch.multinomial(
        model.placement_probabilities, count, replacement=True, generator=generator
    ).T
    with torch.inference_mode():
        exact = planner.value(state.turn, row, 1).item()
        best = planner.action_values(
            state.turn, row.repeat(count, 1), model.subsets(placements), 1
        ).amax(1)
    error = best.std().item() / count**0.5
    assert exact == pytest.approx(best.mean().item(), abs=5 * error + 1e-3)


def test_last_turn_needs_no_value_function(model: BatchModel) -> None:
    """The race after it cannot cost score, so only this turn's gain counts."""

    def unreachable(turn: int, rows: torch.Tensor) -> torch.Tensor:
        raise AssertionError("no decision follows the last one")

    turn = model.decision_turns[-1]
    row = model.row(_decision_state(100))
    subsets = torch.zeros((1, 6), dtype=torch.int32)
    values = Planner(model, unreachable).action_values(turn, row, subsets, 2)
    assert values[0, 0].item() == 0.0
    assert (values[0, 1:] > 0).all()


def test_weights_round_trip(model: BatchModel) -> None:
    value, copied = _value(model), ValueFunction(model, 16)
    copied.load(value.dump())
    row = model.row(_decision_state(50))
    for turn in model.decision_turns:
        assert value(turn, row).item() == copied(turn, row).item()


def test_weights_of_another_shape_are_refused(model: BatchModel) -> None:
    with pytest.raises(ValueError, match="retrain"):
        ValueFunction(model, 8).load(_value(model).dump())


def test_committed_checkpoint_plays() -> None:
    state = _decision_state(60, decisions=5)
    bot = exact_dp.load_bot(REPO / exact_dp.CHECKPOINT)
    prediction = bot.predict(state.clone())
    assert prediction.action in state.legal_actions()
    assert bot.predict(state.clone()) == prediction


def test_impossible_sandbox_numbers_do_not_crash() -> None:
    """The sandbox does not check what is entered; neither may the bot."""
    snapshot = StateSnapshot(
        turn=11,  # a race turn
        stats=(1300, -5, 0, 0, 5000, 0),
        energy=500,
        facility_uses=(-4, 99, 0, 0, 0),
        cards=(CardState(150, 1), *(CardState(-10, 5) for _ in range(5))),
    )
    state = UmaState.from_snapshot(UmaGame(), snapshot)
    bot = exact_dp.load_bot(REPO / exact_dp.CHECKPOINT)
    assert bot.predict(state).action in state.legal_actions()


def test_checkpoint_is_refused_for_another_game() -> None:
    game = UmaGame(races=DEFAULT_RACES[:-1])
    with pytest.raises(ValueError, match="different deck"):
        exact_dp.load_bot(REPO / exact_dp.CHECKPOINT, game=game)


def test_missing_checkpoint_is_reported(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        exact_dp.load_bot(tmp_path / "missing.pt")


def test_training_writes_a_loadable_checkpoint(tmp_path: pathlib.Path) -> None:
    """For a custom game too: workers rebuild its deck and races."""
    game = UmaGame({"initial_speed": 200}, races=DEFAULT_RACES[:2])
    config = exact_dp.ExactDPConfig(
        sweeps=((10, 2), (10, 2)), evaluation_careers=4, hidden=4
    )
    path = tmp_path / "exact.pt"
    exact_dp.train(checkpoint=path, config=config, game=game, processes=2)
    state = game.new_initial_state()
    advance_chance(state, np.random.RandomState(SEED))
    bot = exact_dp.load_bot(path, game=game)
    assert bot.predict(state.clone()).action in state.legal_actions()
