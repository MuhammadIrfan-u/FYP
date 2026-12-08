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
# Provider chain: every Gemini model in order, then every Groq model in order.
# Keys come from GEMINI_API_KEY / GROQ_API_KEY (backend/.env.local).
#
# Note: there is no "gemini-3.1-flash" on this account - the only 3.1 text model
# is gemini-3.1-flash-lite (checked with client.models.list(); the other 3.1
# entries are *-image). Non-lite flash starts at 3.5.
LLM_MODEL = os.environ.get("GEMINI_MODEL", "gemini-3.1-flash-lite")
# Flash-Lite answers in ~1-2 s and is plenty for grounded, context-only Q&A.
# Empty by default: when Gemini is capacity-limited (503), failing over to a
# different provider is both faster and more likely to work than trying another
# Gemini model, each of which costs up to LLM_TIMEOUT_S. Add model names here to
# exhaust Gemini first.
LLM_FALLBACK_MODELS: list[str] = []
LLM_TIMEOUT_S = 30                  # per model; on timeout we move to the next model
MAX_TOKENS = 4096
TEMPERATURE = 0.1                   # low temperature -> faithful, grounded answers

# ---- Groq fallback ----------------------------------------------------------
# OpenAI-compatible REST endpoint, so this needs no extra SDK (httpx only).
# Models verified against GET /openai/v1/models on this key. gpt-oss emits
# reasoning tokens, which count towards max_tokens; 256 measured as sufficient
# for the one-sentence outputs this pipeline asks for.
GROQ_API_URL = "https://api.groq.com/openai/v1/chat/completions"
GROQ_MODELS = ["openai/gpt-oss-120b", "openai/gpt-oss-20b"]
GROQ_TIMEOUT_S = 30

# ---- Provider order --------------------------------------------------------
# Which providers to try, in order; each contributes its own model list above.
# Groq first: Gemini has been answering 503 ("high demand") on every model, and
# each attempt costs up to LLM_TIMEOUT_S. Measured on a 12-chunk job, going
# Gemini-first delayed the first grounded cue to +27 s, by which point a short
# clip has already finished processing. Swap to ["gemini", "groq"] when Gemini
# has capacity again, or to a single entry to disable a provider.
PROVIDER_ORDER = ["groq", "gemini"]

# ---- OCR --------------------------------------------------------------------
# Default install location of the UB-Mannheim Tesseract build on Windows;
# used only if `tesseract` is not already on PATH.
TESSERACT_CMD = os.environ.get("TESSERACT_CMD", r"C:\Program Files\Tesseract-OCR\tesseract.exe")

NO_INFO = "I don't have that information."

# ---- Hybrid retrieval (dense + lexical) -------------------------------------
# Dense (BGE) retrieval alone misses exact coaching vocabulary ("half-turn",
# "one-touch", "open body posture"). We also run an in-memory BM25 pass over the
# same chunks and fuse the two rankings with Reciprocal Rank Fusion (RRF).
RETRIEVAL_MODE = os.environ.get("RAG_RETRIEVAL_MODE", "hybrid")  # "hybrid" | "dense"
CANDIDATE_K = 20        # candidates taken from each retriever before fusion
RRF_K = 60              # RRF damping constant; 60 is the value from the original paper
BM25_K1 = 1.5
BM25_B = 0.75

# ---- Per-window drill feedback ----------------------------------------------
# The Passes tab emits one coaching cue per FEEDBACK_WINDOW_SEC of video. Stats
# for a window are computed over the trailing FEEDBACK_SPAN_SEC so that a 5 s
# window is still judged on enough passes to be meaningful.
FEEDBACK_WINDOW_SEC = 5.0
FEEDBACK_SPAN_SEC = 10.0

# Weakness thresholds (were hard-coded in drill_feedback.build_query).
# Values are coaching conventions for small-sided passing drills, not measured
# constants; they are the knobs to tune once drill footage has been labelled.
MIN_PASSES_PER_MIN = 10.0        # below this the drill is too slow
MAX_BALL_TRAVEL_SEC = 1.5        # above this passes are under-hit / floated
MAX_GAP_SEC = 2.0                # above this the first touch is costing time
MAX_CONNECTION_SHARE_PCT = 50.0  # above this one pairing dominates the drill
MIN_PLAYERS_INVOLVED = 3         # fewer than this is not a team passing pattern

# ---- Drill coach: Training -> Drills -> Passing Drills (drill_coach.py) -----
# Thresholds applied to the drill reports built by app/services/drill_jobs.py.
# Coaching conventions, not measured constants - tune once drill footage is
# labelled.
#
# 2-player and 3-player (triangle) drills: drill_report + rate_players.
# Players 5-15 m apart passing along the ground: a pass roughly every 2 s
# (~30/min) is a good rhythm.
PASSING_MIN_PASSES = 4               # fewer passes than this: too little to judge
PASSING_MIN_PASSES_PER_MIN = 20.0    # below this the drill is too slow
PASSING_MAX_BREAKDOWN_RATE = 0.10    # breakdowns per pass above this: control issue
PASSING_MAX_BALL_TRAVEL_SEC = 1.2    # above this passes are under-hit / bobbling
PASSING_MAX_HOLD_SEC = 1.5           # above this players take too long to release
PASSING_MIN_CONSISTENCY = 60         # rhythm score (0-100) below this is uneven
PASSING_MIN_STABILITY = 50           # position stability (0-100) below this drifts
PASSING_FATIGUE_DROP_PCT = -20.0     # second half this much slower than the first
PASSING_FATIGUE_MIN_PASSES = 12      # ...judged only on drills with this many passes
PASSING_PART_MIN = 7.0               # a player's rating part (0-10) below this is a weakness
# Triangle only: every pass involves 2 of the 3 players, so a fair share for the
# FAR player is ~67% of passes. Below this the triangle is played around them.
TRIANGLE_MIN_FAR_INVOLVEMENT_PCT = 45.0

# Wall drill (1 player): wall_report from drills/wall_drill.py. A round trip of
# about 1 s and a one/two-touch control (~0.6 s) are the rating's "perfect" marks.
WALL_MIN_REPS = 4                    # fewer reps than this: too little to judge
WALL_MIN_SUCCESS_PCT = 80.0          # reps / (reps + misses) below this: accuracy issue
WALL_MAX_RETURN_SEC = 2.0            # round trip above this: pass too soft
WALL_MAX_HOLD_SEC = 1.2              # control before the next kick above this: slow touch
WALL_MIN_REPS_PER_MIN = 15.0         # below this the drill is too slow
WALL_MIN_CONSISTENCY = 60            # rhythm score (0-100) below this is uneven

# One sentence needs nowhere near MAX_TOKENS. Capping the cue/feedback calls
# keeps them fast (they sit inside a video job) and cheap.
#
# Not lower than this: Groq's gpt-oss models are reasoning models and their
# chain of thought counts towards max_tokens. Measured on the whole-drill prompt,
# 256 was consumed entirely by reasoning (finish_reason="length", empty content)
# while 1024 finished in 294 tokens. Gemini stops at the sentence either way.
CUE_MAX_TOKENS = 1024

# Total wall-clock budget for one video's feedback generation. The timeline makes
# several Gemini calls; when the API is slow (observed: repeated 504s, each
# costing LLM_TIMEOUT_S per model) an unbounded loop would add minutes to the
# video job. Once the budget is spent the remaining cues use their fixed lines.
FEEDBACK_BUDGET_S = 60.0

# Prefix each chunk with "<document> - <section> (p. n)" before embedding?
# Measured on eval_queries.json and REJECTED: with only two documents, both about
# passing, the header is near-identical across chunks and dilutes their content
# in a 384-dim embedding. precision@1 fell 0.800 -> 0.667 and MRR 0.889 -> 0.797
# (dense); hybrid 0.867 -> 0.833 / 0.928 -> 0.911. The title/section metadata is
# still stored and used for citations. Re-measure if the corpus grows to many
# distinct documents, where the header should start to pay off.
EMBED_CHUNK_HEADER = False
