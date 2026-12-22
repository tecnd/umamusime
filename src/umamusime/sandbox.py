"""Sandbox: show what each bot would do in a hand-entered state.

    uv run umamusime-sandbox dump --seed 42 --decision 20 -o state.json
    uv run umamusime-sandbox explain state.json --bots mcts,dqn

`explain` reads a StateSnapshot as JSON (a path, or `-` for stdin), rebuilds
the DECISION-phase state, runs each selected bot once, and prints the state
and every bot's choice and per-action numbers. `dump` writes the snapshot of
a seeded random-bot career at one of its decisions, as a file to edit.
"""

from __future__ import annotations

import argparse
import dataclasses
import json
import pathlib
import secrets
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from typing import Any

import numpy as np
from tabulate import tabulate

from .bots import Bot, Prediction
from .bots.base import advance_chance, values_to_dict
from .bots.dqn import _CHECKPOINT, load_bot
from .bots.exact_dp import load_bot as load_exact_dp_bot
from .bots.mcts import MCTSBot
from .bots.mcts_dqn import load_bot as load_mcts_dqn_bot
from .bots.mcts_sampled_futures import SampledFuturesMCTSBot
from .bots.mcts_selfplay import load_bot as load_mcts_selfplay_bot
from .bots.random_bot import RandomBot
from .game import UmaGame
from .rng import split_rngs
from .state import StateSnapshot, UmaState

BotFactory = Callable[[np.random.RandomState, UmaGame, pathlib.Path], Bot]

BOT_FACTORIES: Mapping[str, BotFactory] = {
    "random": lambda rng, game, checkpoint: RandomBot(rng),
    "mcts": lambda rng, game, checkpoint: MCTSBot(random_state=rng),
    "mcts_sampled_futures": lambda rng, game, checkpoint: SampledFuturesMCTSBot(
        random_state=rng
    ),
    "dqn": lambda rng, game, checkpoint: load_bot(checkpoint, game=game),
    "mcts_dqn": lambda rng, game, checkpoint: load_mcts_dqn_bot(
        checkpoint, game=game, random_state=rng
    ),
    # Loads its own checkpoint, which holds the DQN it was trained with.
    "mcts_selfplay": lambda rng, game, checkpoint: load_mcts_selfplay_bot(
        random_state=rng
    ),
    # Loads its own checkpoint too, and uses no randomness.
    "exact_dp": lambda rng, game, checkpoint: load_exact_dp_bot(game=game),
}
# Bots that load the DQN checkpoint and fail without it.
CHECKPOINT_BOTS = ("dqn", "mcts_dqn")
BOT_NAMES = tuple(BOT_FACTORIES)


@dataclasses.dataclass(frozen=True)
class BotReport:
    name: str
    prediction: Prediction
    seconds: float


def explain_bots(
    state: UmaState,
    names: Sequence[str],
    *,
    seed: int,
    checkpoint: pathlib.Path = _CHECKPOINT,
) -> tuple[BotReport, ...]:
    """Run each named bot once on a clone of `state`.

    Every bot gets its own search RandomState from `seed`, so a bot's result
    does not depend on which other bots were selected or their order.
    Raises FileNotFoundError for a CHECKPOINT_BOTS bot when the checkpoint is
    missing, and for mcts_selfplay or exact_dp when their own checkpoint is.
    """
    unknown = [name for name in names if name not in BOT_FACTORIES]
    if unknown:
        raise ValueError(f"Unknown bots {unknown}; choose from {list(BOT_NAMES)}")
    game = state.get_game()
    # Build every bot first, so a missing checkpoint fails before any search.
    bots = [
        (name, BOT_FACTORIES[name](split_rngs(seed).bot_rng, game, checkpoint))
        for name in names
    ]
    reports = []
    for name, bot in bots:
        started = time.perf_counter()
        prediction = bot.predict(state.clone())
        reports.append(BotReport(name, prediction, time.perf_counter() - started))
    return tuple(reports)


def _format_value(value: float | None) -> str:
    if value is None:
        return ""
    return f"{value:.0f}" if float(value).is_integer() else f"{value:.3f}"


def format_reports(state: UmaState, reports: Sequence[BotReport]) -> str:
    """Each bot's choice, then a per-action table of every bot's metrics."""
    lines = [
        f"{report.name}: {state.action_to_string(0, report.prediction.action)}"
        f" ({report.seconds:.1f}s)"
        for report in reports
    ]
    headers = ["action"]
    columns: list[tuple[BotReport, str | None]] = []
    for report in reports:
        headers.append(report.name)
        columns.append((report, None))
        for metric in report.prediction.values:
            headers.append(f"{report.name} {metric}")
            columns.append((report, metric))
    rows = []
    for action in state.legal_actions():
        row = [state.action_to_string(0, action)]
        for report, metric in columns:
            if metric is None:
                row.append("*" if report.prediction.action == action else "")
            else:
                row.append(_format_value(report.prediction.values[metric].get(action)))
        rows.append(row)
    lines.append(
        tabulate(rows, headers=headers, tablefmt="github", disable_numparse=True)
    )
    return "\n".join(lines)


def reports_to_dict(
    state: UmaState, reports: Sequence[BotReport], *, seed: int
) -> dict[str, Any]:
    """JSON-ready results, shared by `explain --json` and the web API.

    Per-action values are keyed by action name, e.g.
    {"name": "mcts", "values": {"visits": {"rest": 32, ...}}}.
    """
    return {
        "seed": seed,
        "snapshot": state.to_snapshot().to_dict(),
        "text": str(state),
        "legal_actions": state.legal_actions(),
        "reports": [
            {
                "name": report.name,
                "action": report.prediction.action,
                "action_name": state.action_to_string(0, report.prediction.action),
                "seconds": report.seconds,
                "values": values_to_dict(report.prediction),
            }
            for report in reports
        ],
    }


def career_snapshot(seed: int, decision: int) -> StateSnapshot:
    """Snapshot at a seeded random-bot career's `decision`-th (0-based) choice."""
    rngs = split_rngs(seed)
    bot = RandomBot(rngs.bot_rng)
    state = UmaGame().new_initial_state()
    advance_chance(state, rngs.career_rng)
    for _ in range(decision):
        if state.is_terminal():
            break
        state.apply_action(bot.predict(state).action)
        advance_chance(state, rngs.career_rng)
    if state.is_terminal():
        raise ValueError(f"Career {seed} ended before decision {decision}")
    return state.to_snapshot()


def _read_snapshot(source: str) -> StateSnapshot:
    text = sys.stdin.read() if source == "-" else pathlib.Path(source).read_text()
    return StateSnapshot.from_dict(json.loads(text))


def _parse_bots(text: str) -> list[str]:
    names = [name.strip() for name in text.split(",") if name.strip()]
    unknown = [name for name in names if name not in BOT_FACTORIES]
    if not names or unknown:
        raise argparse.ArgumentTypeError(f"choose one or more of {','.join(BOT_NAMES)}")
    return names


def _explain(args: argparse.Namespace) -> None:
    seed = args.seed if args.seed is not None else secrets.randbits(32)
    state = UmaState.from_snapshot(UmaGame(), _read_snapshot(args.snapshot))
    if not args.json:
        print(state)
        print(f"Seed: {seed}")
    reports = explain_bots(state, args.bots, seed=seed, checkpoint=args.checkpoint)
    if args.json:
        print(json.dumps(reports_to_dict(state, reports, seed=seed), indent=2))
    else:
        print(format_reports(state, reports))


def _dump(args: argparse.Namespace) -> None:
    text = json.dumps(career_snapshot(args.seed, args.decision).to_dict(), indent=2)
    if args.output is None:
        print(text)
    else:
        pathlib.Path(args.output).write_text(text + "\n")


def main(argv: Sequence[str] | None = None) -> None:
    parser = argparse.ArgumentParser(prog="umamusime-sandbox", description=__doc__)
    commands = parser.add_subparsers(required=True)

    explain = commands.add_parser("explain", help="run bots on a snapshot")
    explain.add_argument("snapshot", help="snapshot JSON path, or - for stdin")
    explain.add_argument(
        "--bots",
        type=_parse_bots,
        default=list(BOT_NAMES),
        help=f"comma-separated subset of {','.join(BOT_NAMES)} (default: all)",
    )
    explain.add_argument(
        "--seed",
        type=int,
        help="search seed for the random and MCTS bots (default: random, printed)",
    )
    explain.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=_CHECKPOINT,
        help=f"DQN checkpoint (default: {_CHECKPOINT})",
    )
    explain.add_argument(
        "--json",
        action="store_true",
        help="print only the results as JSON (same shape as the web API)",
    )
    explain.set_defaults(run=_explain)

    dump = commands.add_parser(
        "dump", help="write a seeded random-bot career's snapshot"
    )
    dump.add_argument("--seed", type=int, required=True, help="career seed")
    dump.add_argument(
        "--decision", type=int, required=True, help="0-based decision index"
    )
    dump.add_argument("-o", "--output", help="output path (default: stdout)")
    dump.set_defaults(run=_dump)

    args = parser.parse_args(argv)
    args.run(args)


if __name__ == "__main__":
    main()
