"""A batched copy of the turn rules and observation, for millions of turns.

UmaState plays one career a node at a time. BatchModel applies whole turns to
many careers at once. It relies on two properties of the rules:

- Placements are rolled fresh every turn, whatever the career looks like. So a
  turn can be described before its placements are known, by a row of
  NUM_COLUMNS integers.
- A training's result depends only on the cards at that facility. So the
  6^6 = 46,656 placement layouts lead to only 5 facilities x 2^6 = 64 subsets
  of cards = 320 different trainings.

The numbers come from tables filled in by the game's own functions, and
tests/test_batch.py checks whole careers against UmaState.
"""

from __future__ import annotations

import dataclasses
import hashlib
import itertools
from typing import TYPE_CHECKING, NamedTuple

import torch

from .actions import (
    NUM_ACTIONS,
    NUM_CARDS,
    NUM_PLACEMENT_OUTCOMES,
    NUM_STATS,
    PLACEMENT_AWAY,
    REST_ACTION,
    TRAINING_ACTIONS,
    TRAINING_FOR_STAT,
    WIT_ACTION,
)
from .calendar import MAX_TURNS, SUMMER_CAMP_TURNS
from .observer import ENERGY_SCALE, GAIN_SCALE
from .scoring import MAX_STAT, MIN_STAT, SKILL_POINT_WEIGHT, stat_score
from .state import CardState, StateSnapshot, UmaState
from .training import (
    FAIL_STATS,
    FRIENDSHIP_PER_TRAINING,
    MAX_ENERGY,
    MAX_FACILITY_LEVEL,
    MAX_FRIENDSHIP,
    RAINBOW_FRIENDSHIP,
    STARTING_ENERGY,
    TRAINING_ENERGY,
    USES_PER_FACILITY_LEVEL,
    train_failure_chance,
)

if TYPE_CHECKING:
    from .game import UmaGame

# A row: speed, stamina, power, guts, wit, energy, five facility use counts,
# six card friendships. Skill points are left out: they only add to the score.
NUM_FACILITIES = 5
STATS = slice(0, 5)
ENERGY = 5
USES = slice(6, 11)
FRIENDSHIP = slice(11, 17)
NUM_COLUMNS = 17

# Cards at one facility, as a bit mask over the deck.
NUM_SUBSETS = 1 << NUM_CARDS

# Energy after a training runs from below 0 (cost above current energy) to
# above 100 (wit recovery at full energy). Offset for the failure table.
_ENERGY_OFFSET = 100


@dataclasses.dataclass(frozen=True)
class TurnStart:
    """What happens at the start of a turn, before any decision."""

    energy: int = 0
    speed: int = 0
    stamina: int = 0
    # Minimum speed and stamina, on a race turn.
    gate: tuple[int, int] | None = None


class Step(NamedTuple):
    """One decision per row, played up to the next decision turn."""

    rows: torch.Tensor
    # Score gained.
    rewards: torch.Tensor
    # Whether the career passed the races on the way.
    alive: torch.Tensor
    # Skill points gained. Rows leave them out, and rewards include them.
    skill_points: torch.Tensor


class BatchModel:
    """Turn transitions of one UmaGame over a batch of rows.

    Every row of a batch is at the same decision turn. After a decision, all
    surviving rows are at `next_turn[turn]`, which is MAX_TURNS once no
    decisions remain.
    """

    def __init__(self, game: UmaGame) -> None:
        self.game = game
        self.starts = tuple(self._turn_start(turn) for turn in range(MAX_TURNS))
        self.decision_turns = tuple(
            turn for turn in range(MAX_TURNS) if self.starts[turn].gate is None
        )
        self.next_turn = tuple(
            next((t for t in self.decision_turns if t > turn), MAX_TURNS)
            for turn in range(MAX_TURNS)
        )
        self.stat_scores = torch.tensor(
            [stat_score(value) for value in range(MAX_STAT + 1)], dtype=torch.float32
        )
        # (action, level, subset, rainbow mask) -> six stat gains.
        self._gains = self._gains_table()
        self._fail_gains = torch.tensor(FAIL_STATS, dtype=torch.int32)
        self._energy = torch.tensor(TRAINING_ENERGY, dtype=torch.int32)
        # Energy recovered on wit, by the mask of rainbowed cards there.
        self._recovery = torch.tensor(
            [
                sum(
                    card.wit_friendship_recovery
                    for index, card in enumerate(game.cards)
                    if mask >> index & 1
                )
                for mask in range(NUM_SUBSETS)
            ],
            dtype=torch.int32,
        )
        # A failed wit training depends on its cards only through recovery.
        self.recovery_cards = sum(
            1 << index
            for index, card in enumerate(game.cards)
            if card.wit_friendship_recovery
        )
        self._fail_chance = torch.tensor(
            [
                [
                    train_failure_chance(action, after - _ENERGY_OFFSET)
                    for after in range(2 * _ENERGY_OFFSET + MAX_ENERGY)
                ]
                for action in range(NUM_ACTIONS)
            ],
            dtype=torch.float32,
        )
        self._bits = torch.tensor([1 << i for i in range(NUM_CARDS)], dtype=torch.int32)
        self.placement_probabilities = torch.tensor(
            [[p for _, p in outcomes] for outcomes in game.placement_outcomes],
            dtype=torch.float32,
        )
        self._prepare_layouts()
        self._prepare_observations()

    # ----- Tables ----------------------------------------------------------

    def _turn_start(self, turn: int) -> TurnStart:
        game = self.game
        event = game.events_by_turn.get(turn)
        race = game.races_by_turn.get(turn)
        inspired = event is not None and event.inspiration
        return TurnStart(
            energy=event.energy if event is not None else 0,
            speed=game.inspiration_speed if inspired else 0,
            stamina=game.inspiration_stamina if inspired else 0,
            gate=(race.min_speed, race.min_stamina) if race is not None else None,
        )

    def _gains_table(self) -> torch.Tensor:
        table = torch.zeros(
            (NUM_ACTIONS, MAX_FACILITY_LEVEL, NUM_SUBSETS, NUM_SUBSETS, NUM_STATS),
            dtype=torch.int32,
        )
        # Any turn outside summer camp, so facility uses set the level.
        turn = SUMMER_CAMP_TURNS.index(False)
        for level, subset in itertools.product(
            range(MAX_FACILITY_LEVEL), range(NUM_SUBSETS)
        ):
            uses = (level * USES_PER_FACILITY_LEVEL,) * NUM_FACILITIES
            for action in TRAINING_ACTIONS:
                # Only the rainbowed cards that attend can matter.
                gains = {}
                for rainbow in range(NUM_SUBSETS):
                    if rainbow & ~subset:
                        continue
                    cards = tuple(
                        CardState(
                            RAINBOW_FRIENDSHIP if rainbow >> i & 1 else 0,
                            action if subset >> i & 1 else PLACEMENT_AWAY,
                        )
                        for i in range(NUM_CARDS)
                    )
                    state = UmaState.from_snapshot(
                        self.game,
                        StateSnapshot(turn, (0,) * NUM_STATS, 0, uses, cards),
                    )
                    gains[rainbow] = state.training_gains(action)
                table[action, level, subset] = torch.tensor(
                    [gains[rainbow & subset] for rainbow in range(NUM_SUBSETS)]
                )
        return table

    def _prepare_layouts(self) -> None:
        """Every placement of all cards but the last, for expected_best()."""
        layouts = torch.tensor(
            list(itertools.product(range(NUM_PLACEMENT_OUTCOMES), repeat=NUM_CARDS - 1))
        )
        first = self.placement_probabilities[:-1]
        self._layout_probabilities = (
            first.double()[torch.arange(NUM_CARDS - 1), layouts].prod(1).float()
        )
        # Per facility, the subset of those cards standing on it.
        self._layout_subsets = torch.stack(
            [
                ((layouts == action) * self._bits[:-1]).sum(1)
                for action in sorted(TRAINING_ACTIONS)
            ]
        )

    def _prepare_observations(self) -> None:
        """Per turn: how far off the next race is, and the race stats to reach."""
        next_races = []
        for turn in range(MAX_TURNS):
            upcoming = [race for race in self.game.races if race.turn >= turn]
            if upcoming:
                race = upcoming[0]
                hardest = max(race.min_stamina for race in upcoming)
                next_races.append(
                    (race.turn - turn, race.min_speed, race.min_stamina, hardest)
                )
            else:
                next_races.append(None)
        self._next_races = tuple(next_races)
        self._cards_at = torch.tensor(
            [mask.bit_count() for mask in range(NUM_SUBSETS)], dtype=torch.int32
        )
        # Per facility, the cards whose specialty it is.
        self._specialists = torch.tensor(
            [
                sum(
                    1 << index
                    for index, card in enumerate(self.game.cards)
                    if TRAINING_FOR_STAT[card.main_stat] == action
                )
                for action in sorted(TRAINING_ACTIONS)
            ],
            dtype=torch.int32,
        )

    def fingerprint(self) -> str:
        """Changes whenever the deck, races, events, or training numbers do."""
        digest = hashlib.sha256()
        for table in (
            self.stat_scores,
            self._gains,
            self._fail_gains,
            self._energy,
            self._recovery,
            self._fail_chance,
            self.placement_probabilities,
        ):
            digest.update(table.numpy().tobytes())
        rules = (
            self.starts,
            SUMMER_CAMP_TURNS,
            self.game.initial_stats,
            USES_PER_FACILITY_LEVEL,
            FRIENDSHIP_PER_TRAINING,
            RAINBOW_FRIENDSHIP,
            SKILL_POINT_WEIGHT,
            [card.initial_friendship for card in self.game.cards],
        )
        digest.update(repr(rules).encode())
        return digest.hexdigest()

    # ----- Rows ------------------------------------------------------------

    def row(self, state: UmaState) -> torch.Tensor:
        """One state as a batch of one row; its placements are not included.

        Stats entered beyond their limits are clipped, as the game would on the
        next change.
        """
        snapshot = state.to_snapshot()
        return torch.tensor(
            [
                [
                    *(max(MIN_STAT, min(MAX_STAT, s)) for s in snapshot.stats[:5]),
                    snapshot.energy,
                    *snapshot.facility_uses,
                    *(card.friendship for card in snapshot.cards),
                ]
            ],
            dtype=torch.int32,
        )

    def subsets(self, placements: torch.Tensor) -> torch.Tensor:
        """(rows, cards) placements -> (rows, actions) masks of who attends."""
        actions = torch.arange(NUM_ACTIONS)
        masks = ((placements[:, None, :] == actions[:, None]) * self._bits).sum(2)
        # Placement 0 is away, not rest: nobody attends a rest.
        masks[:, REST_ACTION] = 0
        return masks.int()

    # ----- Transitions -----------------------------------------------------

    def _levels(
        self, turn: int, rows: torch.Tensor, actions: torch.Tensor
    ) -> torch.Tensor:
        """0-based facility levels; meaningless but valid for rest."""
        if SUMMER_CAMP_TURNS[turn]:
            return torch.full_like(actions, MAX_FACILITY_LEVEL - 1)
        facility = (actions - 1).clamp_min(0).long()
        uses = rows[:, USES].gather(1, facility[:, None])[:, 0]
        return (uses // USES_PER_FACILITY_LEVEL).clamp(0, MAX_FACILITY_LEVEL - 1)

    def _rainbows(self, rows: torch.Tensor) -> torch.Tensor:
        rainbowed = rows[:, FRIENDSHIP] >= RAINBOW_FRIENDSHIP
        return (rainbowed * self._bits).sum(1).int()

    def _energy_after(
        self,
        turn: int,
        rows: torch.Tensor,
        actions: torch.Tensor,
        subsets: torch.Tensor,
    ) -> torch.Tensor:
        """Energy after a success, before clipping."""
        recovery = self._recovery[subsets & self._rainbows(rows)]
        return (
            rows[:, ENERGY]
            + self._energy[actions, self._levels(turn, rows, actions)]
            + torch.where(actions == WIT_ACTION, recovery, 0)
        )

    def failure_chance(
        self,
        turn: int,
        rows: torch.Tensor,
        actions: torch.Tensor,
        subsets: torch.Tensor,
    ) -> torch.Tensor:
        return self._chance_at(
            actions, self._energy_after(turn, rows, actions, subsets)
        )

    def _chance_at(
        self, actions: torch.Tensor, energy_after: torch.Tensor
    ) -> torch.Tensor:
        # The chance is 0 or 1 well inside the table, whatever energy is entered.
        last = self._fail_chance.shape[1] - 1
        return self._fail_chance[
            actions, (energy_after + _ENERGY_OFFSET).clamp(0, last)
        ]

    def training_gains(
        self,
        turn: int,
        rows: torch.Tensor,
        actions: torch.Tensor,
        subsets: torch.Tensor,
    ) -> torch.Tensor:
        """The six stat gains of a success, as UmaState.training_gains()."""
        levels = self._levels(turn, rows, actions)
        return self._gains[actions, levels, subsets, self._rainbows(rows)]

    def step(
        self,
        turn: int,
        rows: torch.Tensor,
        actions: torch.Tensor,
        subsets: torch.Tensor,
        success: torch.Tensor,
        *,
        gates: bool = True,
    ) -> Step:
        """Play one decision per row, up to the next decision turn.

        `subsets` is the mask of cards attending each row's action. The
        returned rows are at next_turn[turn]. gates=False skips the race
        checks, to see turns a failing career would never reach.
        """
        gains = torch.where(
            success[:, None],
            self.training_gains(turn, rows, actions, subsets),
            self._fail_gains[actions],
        )
        after = rows.clone()
        # A failed wit training still recovers energy.
        after[:, ENERGY] = torch.where(
            success | (actions == WIT_ACTION),
            self._energy_after(turn, rows, actions, subsets).clamp(0, MAX_ENERGY),
            rows[:, ENERGY],
        )
        facilities = torch.arange(1, NUM_FACILITIES + 1)
        after[:, USES] += (actions[:, None] == facilities) & success[:, None]
        attended = ((subsets[:, None] & self._bits) != 0) & success[:, None]
        after[:, FRIENDSHIP] = (
            rows[:, FRIENDSHIP] + FRIENDSHIP_PER_TRAINING * attended
        ).clamp_max(MAX_FRIENDSHIP)
        after[:, STATS] = (rows[:, STATS] + gains[:, :5]).clamp(MIN_STAT, MAX_STAT)

        rewards = SKILL_POINT_WEIGHT * gains[:, 5]
        alive = torch.ones(len(rows), dtype=torch.bool)
        scored = after[:, STATS].clone()
        for start in self.starts[turn + 1 : self.next_turn[turn] + 1]:
            if start.energy:
                after[:, ENERGY] = (after[:, ENERGY] + start.energy).clamp(
                    0, MAX_ENERGY
                )
            if start.speed or start.stamina:
                boosts = torch.tensor([start.speed, start.stamina], dtype=torch.int32)
                after[:, :2] = (after[:, :2] + boosts).clamp(MIN_STAT, MAX_STAT)
                # A career that already ended scores nothing more.
                scored[:, :2] = torch.where(alive[:, None], after[:, :2], scored[:, :2])
            if start.gate is not None and gates:
                speed, stamina = start.gate
                alive &= (after[:, 0] >= speed) & (after[:, 1] >= stamina)
        rewards = rewards + (
            self.stat_scores[scored] - self.stat_scores[rows[:, STATS]]
        ).sum(1)
        return Step(after, rewards, alive, gains[:, 5])

    # ----- Observations ----------------------------------------------------

    def observations(
        self,
        turn: int,
        rows: torch.Tensor,
        skill_points: torch.Tensor,
        placements: torch.Tensor,
    ) -> torch.Tensor:
        """UmaObserver's tensor for every row, with its cards placed.

        `placements` is (rows, cards). The values are exactly equal to
        UmaState.observation_tensor(); change both together.
        """
        count = len(rows)
        trainings = torch.arange(1, NUM_FACILITIES + 1)
        attending = self.subsets(placements)[:, 1:]
        rainbows = self._rainbows(rows)[:, None]
        if SUMMER_CAMP_TURNS[turn]:
            levels = torch.full((count, NUM_FACILITIES), MAX_FACILITY_LEVEL - 1)
        else:
            levels = rows[:, USES] // USES_PER_FACILITY_LEVEL
            levels = levels.clamp(0, MAX_FACILITY_LEVEL - 1)

        base = torch.cat(
            [
                torch.full((count, 1), turn / MAX_TURNS),
                rows[:, STATS] / MAX_STAT,
                skill_points[:, None] / self.game.skill_point_obs_scale,
                rows[:, ENERGY, None] / STARTING_ENERGY,
                (levels + 1) / MAX_FACILITY_LEVEL,
            ],
            dim=1,
        )
        cards = torch.zeros(count, NUM_CARDS, NUM_PLACEMENT_OUTCOMES + 1)
        cards.scatter_(2, placements[:, :, None].long(), 1.0)
        cards[:, :, -1] = rows[:, FRIENDSHIP] / MAX_FRIENDSHIP

        margins = torch.zeros(count, 4)
        next_race = self._next_races[turn]
        if next_race is not None:
            turns, *minimums = next_race
            margins[:, 0] = turns / MAX_TURNS
            # Speed and stamina for the next race, then the hardest stamina.
            margins[:, 1:] = (
                rows[:, [0, 1, 1]] - torch.tensor(minimums, dtype=torch.int32)
            ) / MAX_STAT

        energy_deltas = self._energy[trainings, levels]
        wit = WIT_ACTION - 1
        energy_deltas[:, wit] += self._recovery[attending[:, wit] & rainbows[:, 0]]
        trained = torch.cat(
            [
                self._gains[trainings, levels, attending, rainbows] / GAIN_SCALE,
                self._chance_at(trainings, rows[:, ENERGY, None] + energy_deltas)[
                    :, :, None
                ],
                energy_deltas[:, :, None] / ENERGY_SCALE,
                self._cards_at[attending][:, :, None] / NUM_CARDS,
            ],
            dim=2,
        )
        return torch.cat(
            [
                base,
                cards.flatten(1),
                margins,
                trained.flatten(1),
                (rows[:, FRIENDSHIP] >= RAINBOW_FRIENDSHIP).float(),
                self._cards_at[attending & rainbows & self._specialists] / NUM_CARDS,
            ],
            dim=1,
        )

    # ----- Placements ------------------------------------------------------

    def sample_placements(self, count: int, generator: torch.Generator) -> torch.Tensor:
        """(count, cards) placements for one turn, drawn as the game does."""
        return torch.stack(
            [
                torch.multinomial(p, count, replacement=True, generator=generator)
                for p in self.placement_probabilities
            ],
            dim=1,
        )

    def expected_best(self, rest: torch.Tensor, trained: torch.Tensor) -> torch.Tensor:
        """The exact mean, over all 46,656 layouts, of the best action's value.

        `rest` is (rows,) and `trained` is (facilities, subsets, rows): what
        each training is worth with each subset of cards attending. The last
        card is handled apart from the other five, which leaves 7,776 layouts
        to look up: it changes the subset at one facility, so the best of the
        other facilities is shared by several layouts.
        """
        last = 1 << (NUM_CARDS - 1)
        chances = self.placement_probabilities[-1].tolist()
        without = [
            values.index_select(0, subsets)
            for values, subsets in zip(trained, self._layout_subsets)
        ]
        # before[i] is the best of rest and every facility before i; `after`
        # becomes the best of every facility after it. Large buffers are
        # reused, because allocating them costs as much as the arithmetic.
        before = [rest.expand_as(without[0])]
        for values in without[:-1]:
            before.append(torch.maximum(before[-1], values))
        total = torch.maximum(before[-1], without[-1])
        total *= chances[PLACEMENT_AWAY]
        best = torch.empty_like(total)
        after = without[-1]
        for facility in reversed(range(NUM_FACILITIES)):
            subsets = self._layout_subsets[facility] | last
            torch.index_select(trained[facility], 0, subsets, out=best)
            torch.maximum(best, before[facility], out=best)
            if facility < NUM_FACILITIES - 1:
                torch.maximum(best, after, out=best)
                torch.maximum(after, without[facility], out=after)
            total.add_(best, alpha=chances[facility + 1])
        return self._layout_probabilities @ total
