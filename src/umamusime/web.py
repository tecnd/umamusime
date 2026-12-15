"""Web UI for the sandbox: edit a snapshot in a form and explain bots on it.

    uv run umamusime-web [--host 127.0.0.1] [--port 8000] [--checkpoint PATH]

The page posts the same StateSnapshot JSON the CLI reads to a small JSON
API, which runs `sandbox.explain_bots` and returns each bot's choice and
per-action numbers. Bots run synchronously, once, with no time budget.
"""

from __future__ import annotations

import argparse
import importlib.resources
import pathlib
import secrets
from typing import Any

from fastapi import FastAPI, HTTPException
from fastapi.responses import HTMLResponse
from pydantic import BaseModel, Field

from .actions import ACTION_NAMES, NUM_CARDS, NUM_STATS, PLACEMENT_AWAY
from .bots.dqn import _CHECKPOINT
from .calendar import MAX_TURNS
from .cards import STATS
from .game import UmaGame
from .sandbox import BOT_NAMES, career_snapshot, explain_bots
from .state import StateSnapshot, UmaState

NUM_FACILITIES = 5


class CardModel(BaseModel):
    friendship: int
    placement: int


class SnapshotModel(BaseModel):
    """StateSnapshot as JSON: shapes only, no game-validity checks."""

    turn: int
    stats: list[int] = Field(min_length=NUM_STATS, max_length=NUM_STATS)
    energy: int
    facility_uses: list[int] = Field(
        min_length=NUM_FACILITIES, max_length=NUM_FACILITIES
    )
    cards: list[CardModel] = Field(min_length=NUM_CARDS, max_length=NUM_CARDS)

    def to_snapshot(self) -> StateSnapshot:
        return StateSnapshot.from_dict(self.model_dump())


class StateRequest(BaseModel):
    snapshot: SnapshotModel


class ExplainRequest(BaseModel):
    snapshot: SnapshotModel
    bots: list[str] = Field(min_length=1)
    # None draws a random seed, which the response reports.
    seed: int | None = Field(default=None, ge=0, le=2**32 - 1)


def _state(snapshot: SnapshotModel, game: UmaGame) -> UmaState:
    return UmaState.from_snapshot(game, snapshot.to_snapshot())


def create_app(checkpoint: pathlib.Path = _CHECKPOINT) -> FastAPI:
    app = FastAPI(title="Umamusime sandbox")
    game = UmaGame()

    @app.get("/", response_class=HTMLResponse)
    def index() -> str:
        page = importlib.resources.files("umamusime").joinpath("web_index.html")
        return page.read_text(encoding="utf-8")

    @app.get("/api/meta")
    def meta() -> dict[str, Any]:
        return {
            "bots": list(BOT_NAMES),
            "dqn_checkpoint": str(checkpoint),
            "dqn_checkpoint_exists": checkpoint.exists(),
            "actions": list(ACTION_NAMES),
            "stats": list(STATS),
            "facilities": list(STATS[:NUM_FACILITIES]),
            "placements": [
                "away" if index == PLACEMENT_AWAY else STATS[index - 1]
                for index in range(NUM_FACILITIES + 1)
            ],
            "cards": [
                {"name": card.name, "main_stat": card.main_stat} for card in game.cards
            ],
            "max_turns": MAX_TURNS,
            "default_snapshot": career_snapshot(42, 0).to_dict(),
        }

    @app.get("/api/example")
    def example(seed: int, decision: int) -> dict[str, Any]:
        try:
            return career_snapshot(seed, decision).to_dict()
        except ValueError as error:
            raise HTTPException(400, str(error)) from error

    @app.post("/api/state")
    def state_text(request: StateRequest) -> dict[str, str]:
        return {"text": str(_state(request.snapshot, game))}

    @app.post("/api/explain")
    def explain(request: ExplainRequest) -> dict[str, Any]:
        seed = request.seed if request.seed is not None else secrets.randbits(32)
        state = _state(request.snapshot, game)
        try:
            reports = explain_bots(
                state, request.bots, seed=seed, checkpoint=checkpoint
            )
        except (ValueError, FileNotFoundError) as error:
            raise HTTPException(400, str(error)) from error
        return {
            "seed": seed,
            "text": str(state),
            "legal_actions": state.legal_actions(),
            "reports": [
                {
                    "name": report.name,
                    "action": report.explanation.action,
                    "seconds": report.seconds,
                    "values": {
                        metric: {str(action): value for action, value in by.items()}
                        for metric, by in report.explanation.values.items()
                    },
                }
                for report in reports
            ],
        }

    return app


def main() -> None:
    import uvicorn

    parser = argparse.ArgumentParser(prog="umamusime-web", description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument(
        "--checkpoint",
        type=pathlib.Path,
        default=_CHECKPOINT,
        help=f"DQN checkpoint (default: {_CHECKPOINT})",
    )
    args = parser.parse_args()
    uvicorn.run(create_app(args.checkpoint), host=args.host, port=args.port)


if __name__ == "__main__":
    main()
