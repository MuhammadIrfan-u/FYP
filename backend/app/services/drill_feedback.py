"""Bridge from the passes worker to the Rag_Passes_Drill feedback module.

The RAG lives in ``backend/Rag_Passes_Drill`` as a standalone package of scripts
(``import config`` / ``import rag``), so its folder is put on ``sys.path`` and the
heavy imports (sentence-transformers, chromadb, google-genai) happen lazily on
the first call. Any failure is logged and returns ``None`` so a missing index or
API key never fails the pass-detection job itself.
"""

from __future__ import annotations

import logging
import sys
from pathlib import Path
from typing import Any

logger = logging.getLogger(__name__)

RAG_DIR = Path(__file__).resolve().parents[2] / "Rag_Passes_Drill"


def generate_drill_feedback(
    pass_events: list[dict[str, Any]], duration_sec: float
) -> dict[str, Any] | None:
    try:
        if str(RAG_DIR) not in sys.path:
            sys.path.insert(0, str(RAG_DIR))
        from drill_feedback import drill_feedback

        return drill_feedback(pass_events, duration_sec)
    except Exception:  # noqa: BLE001
        logger.exception("Passes-drill feedback (RAG + Gemini) failed")
        return None
