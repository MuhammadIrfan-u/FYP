"""Bridge from the passes worker to the Rag_Passes_Drill feedback module.

The RAG lives in ``backend/Rag_Passes_Drill`` as a standalone package of scripts
(``import config`` / ``import rag``), so its folder is put on ``sys.path`` and the
heavy imports (sentence-transformers, chromadb, google-genai) happen lazily on
the first call. Any failure is logged and returns ``None`` so a missing index or
API key never fails the pass-detection job itself.

The returned dict holds the whole-drill sentence (``feedback``, ``stats``,
``sources``, ``model``) plus ``timeline``: one coaching cue per
``config.FEEDBACK_WINDOW_SEC`` of video, which the Passes tab pins to the
scrubber. A transient Gemini outage degrades individual cues to fixed coaching
lines (flagged ``grounded: False``) rather than losing the whole job.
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
    except Exception:
        logger.exception("Passes-drill feedback (RAG + Gemini) failed")
        return None


def create_feedback_session() -> Any | None:
    """A ``FeedbackSession`` for progressive per-window feedback, or ``None``.

    Returning ``None`` (missing index, missing dependency, no API key) lets the
    video worker carry on without per-chunk feedback instead of failing the job.
    """
    try:
        if str(RAG_DIR) not in sys.path:
            sys.path.insert(0, str(RAG_DIR))
        from drill_feedback import FeedbackSession

        return FeedbackSession()
    except Exception:
        logger.exception("Could not start the passes-drill feedback session")
        return None
