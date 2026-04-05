"""
Central configuration module loaded from `.env`.

All tunables live here. Downstream modules import typed constants; they never
re-read os.environ directly so there is exactly one source of truth.
"""
import os
from dotenv import load_dotenv

load_dotenv()

# ---------------------------------------------------------------------------
# LLM / API
# ---------------------------------------------------------------------------
GEMINI_API_KEY: str = os.getenv("GEMINI_API_KEY", "")
GEMINI_MODEL: str   = os.getenv("GEMINI_MODEL", "gemini-1.5-flash")

LLM_BACKEND: str             = os.getenv("LLM_BACKEND", "local").lower()
LOCAL_LLM_MODEL: str         = os.getenv("LOCAL_LLM_MODEL", "models/flan-t5-base")
LOCAL_LLM_MAX_NEW_TOKENS: int = int(os.getenv("LOCAL_LLM_MAX_NEW_TOKENS", 256))

# ---------------------------------------------------------------------------
# Embedding model
# ---------------------------------------------------------------------------
EMBED_MODEL: str = os.getenv("EMBED_MODEL", "models/bge-small-en-v1.5")
# Ordered fallback list: local path first, then HF hub identifiers.
EMBED_MODEL_FALLBACKS: list[str] = [
    EMBED_MODEL,
    "BAAI/bge-small-en-v1.5",
    "sentence-transformers/all-MiniLM-L6-v2",
]

# ---------------------------------------------------------------------------
# Data directories
# ---------------------------------------------------------------------------
RESUME_DIR:   str = os.getenv("RESUME_DIR",   "data/resumes")
JD_DIR:       str = os.getenv("JD_DIR",       "data/job_descriptions")
FEEDBACK_DIR: str = os.getenv("FEEDBACK_DIR", "data/feedback")

# ---------------------------------------------------------------------------
# Ranking weights (initial / default values)
# ---------------------------------------------------------------------------
W_COSINE:  float = float(os.getenv("W_COSINE",  0.40))
W_JACCARD: float = float(os.getenv("W_JACCARD", 0.25))
W_EXP:     float = float(os.getenv("W_EXP",     0.20))
W_ATS:     float = float(os.getenv("W_ATS",     0.15))

# Final score blend: cross-encoder vs hybrid.
# NOTE: keep these consistent — query_pipeline also uses them as the default.
W_FINAL_CE:     float = float(os.getenv("W_FINAL_CE",     0.70))
W_FINAL_HYBRID: float = float(os.getenv("W_FINAL_HYBRID", 0.30))

# ---------------------------------------------------------------------------
# Feedback / learning
# ---------------------------------------------------------------------------
EMA_ALPHA: float = float(os.getenv("EMA_ALPHA", 0.1))

# ---------------------------------------------------------------------------
# Retrieval / ranking window sizes
# ---------------------------------------------------------------------------
TOP_K:      int = int(os.getenv("TOP_K",      20))   # dense retrieval pool
TOP_RERANK: int = int(os.getenv("TOP_RERANK", 10))   # cross-encoder window
TOP_RAG:    int = int(os.getenv("TOP_RAG",     5))   # UI / explanation window

# ---------------------------------------------------------------------------
# Weight clamp bounds
# ---------------------------------------------------------------------------
WEIGHT_MIN: float = 0.05
WEIGHT_MAX: float = 0.60

FINAL_BLEND_MIN: float = float(os.getenv("FINAL_BLEND_MIN", 0.05))
FINAL_BLEND_MAX: float = float(os.getenv("FINAL_BLEND_MAX", 0.95))
