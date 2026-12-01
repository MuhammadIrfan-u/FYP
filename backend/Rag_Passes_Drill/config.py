"""Shared configuration for the RAG pipeline (ingest, retrieval, answering, evaluation)."""
import os
from pathlib import Path

from dotenv import load_dotenv

ROOT = Path(__file__).resolve().parent
load_dotenv(ROOT.parent / ".env.local")   # backend/.env.local -> GEMINI_API_KEY etc.

# Quieter Hugging Face / transformers console output (progress bars, symlink notice).
os.environ.setdefault("HF_HUB_DISABLE_PROGRESS_BARS", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("TRANSFORMERS_VERBOSITY", "error")

# ---- Corpus -----------------------------------------------------------------
PDF_DIR = ROOT / "knowledge_Base"   # folder that holds the passing / receiving coaching PDFs
CHROMA_DIR = ROOT / "chroma_db"     # persisted vector DB
COLLECTION = "passing_drills"

# ---- Chunking ---------------------------------------------------------------
# ~1000 characters is roughly 200-250 tokens: small enough to be topically
# focused, large enough to keep a full argument/paragraph together.
# 200 characters (20%) of overlap keeps sentences that straddle a boundary
# retrievable from either side.
CHUNK_SIZE = 1000
CHUNK_OVERLAP = 200
MIN_CHUNK_CHARS = 80                # drop tiny fragments (page numbers, headers)
OCR_MIN_TEXT_CHARS = 50             # pages with less text than this get OCR'd

# ---- Embeddings -------------------------------------------------------------
# BGE-small: strong retrieval quality for its size, runs locally on CPU.
EMBED_MODEL = "BAAI/bge-small-en-v1.5"
# BGE models are trained with this instruction prefix for *queries* only.
QUERY_PREFIX = "Represent this sentence for searching relevant passages: "

# ---- Retrieval --------------------------------------------------------------
TOP_K = 5
# If the best cosine similarity is below this, we answer "I don't have that
# information." Tuned on the evaluation queries (see evaluate.py --tune).
SIMILARITY_THRESHOLD = 0.60

# ---- Generation -------------------------------------------------------------
# Gemini API key is read from GEMINI_API_KEY (loaded from .env below).
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
# Flash-Lite answers in ~1-2 s and is plenty for grounded, context-only Q&A.
# Tried in order if the primary model is overloaded (503/504) or unavailable (404).
LLM_FALLBACK_MODELS = ["gemini-3.5-flash", "gemini-3.8-flash"]
LLM_TIMEOUT_S = 30                  # per model; on timeout we move to the next model
MAX_TOKENS = 4096
TEMPERATURE = 0.1                   # low temperature -> faithful, grounded answers

# ---- OCR --------------------------------------------------------------------
# Default install location of the UB-Mannheim Tesseract build on Windows;
# used only if `tesseract` is not already on PATH.
TESSERACT_CMD = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

NO_INFO = "I don't have that information."
