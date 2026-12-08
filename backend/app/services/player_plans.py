"""API routes for the player training-plan RAG in ``backend/Rag_Plans``."""

from __future__ import annotations

import logging
import sys
from pathlib import Path

from fastapi import APIRouter, HTTPException
from pydantic import BaseModel, Field

logger = logging.getLogger(__name__)

PLANS_DIR = Path(__file__).resolve().parents[2] / "Rag_Plans"
router = APIRouter(prefix="/api/player-plans", tags=["player-plans"])


class PlanRequest(BaseModel):
    player_name: str = Field(min_length=1, max_length=80)


def _on_path() -> None:
    if str(PLANS_DIR) not in sys.path:
        sys.path.append(str(PLANS_DIR))


# Plain ``def`` routes: FastAPI runs them in its thread pool, so embedding and
# LLM calls do not block the event loop.
@router.get("/players")
def list_players():
    _on_path()
    from player_data import load_players

    players, source, warning = load_players()
    return {
        "data_source": source,
        "warning": warning,
        "players": [{"name": p["name"], "position": p["position"]} for p in players],
    }


@router.post("/generate")
def generate(request: PlanRequest):
    _on_path()
    from planner import create_plan
    from player_data import PlayerNotFound

    try:
        return create_plan(request.player_name)
    except PlayerNotFound as exc:
        raise HTTPException(status_code=404, detail=str(exc)) from exc
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    except RuntimeError as exc:
        raise HTTPException(status_code=503, detail=str(exc)) from exc
    except Exception as exc:
        logger.exception("Training-plan generation failed")
        raise HTTPException(
            status_code=500, detail="Training-plan generation failed."
        ) from exc
