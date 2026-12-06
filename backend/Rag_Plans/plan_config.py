"""Settings for the player training-plan RAG (separate from the passes-drill RAG)."""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
KNOWLEDGE_DIR = ROOT / "knowledge_base"
CHROMA_DIR = ROOT / "chroma_db"
SEED_FILE = ROOT / "data" / "players_seed.json"
COLLECTION = "training_plans"

# PDF parsing, chunking, BM25 and the LLM provider chain are shared with the
# passes-drill RAG, whose scripts import each other as top-level modules.
SHARED_RAG_DIR = ROOT.parent / "Rag_Passes_Drill"
if str(SHARED_RAG_DIR) not in sys.path:
    sys.path.append(str(SHARED_RAG_DIR))

import config as shared  # noqa: E402  (also loads backend/.env.local)

TOP_K = 3                      # passages per focus area
MIN_SIMILARITY = shared.SIMILARITY_THRESHOLD
MAX_FOCUS_AREAS = 3
PLAN_MAX_TOKENS = 6000         # gpt-oss reasoning tokens count towards this

# Which focus areas each document can support. Retrieval for an area only looks
# at its own documents. An area with no document is reported as not covered.
DOCUMENT_AREAS = {
    "FIFA_Session_Plan_peacock-passing and receiving-new.pdf": ["passing", "retention"],
    "FIFA_Session_Plan_Creating_Chances.pdf": ["finishing"],
    "FIFA_Session_Plan_Grassroots_109.pdf": ["finishing"],
    "Talent_coach_06-4.pdf": ["finishing"],
    "Talent_coach_11-3.pdf": ["finishing"],
    "FIFA_Session_Plan_branco-ball-mastering-new.pdf": ["dribbling", "retention"],
    "FIFA_Session_Plan_FIFA_Session_Plan_marques_ball_manipulation-new.pdf": ["dribbling", "retention"],
    "FIFA_Session_Plan_sundowns-u15-new.pdf": ["defending", "dribbling"],
    "FIFA_Session_Plan_Wilson_defending_unit.pdf": ["defending"],
    "Talent_coach_13-2.pdf": ["defending"],
    "FIFA_Session_Plan_Maya-1.pdf": ["defending"],
    "Costa-Rica-session-2-new.pdf": ["defending"],
    "Talent_coach_12-1.pdf": ["defending"],
}
