"""
Resume enrichment pipeline for a single candidate document.

Outputs attached to each resume:
- Structured extraction (`ResumeData`) from 3-tier parser.
- Full-document embedding for retrieval/ranking.
- Per-section embeddings for section-level RAG retrieval.
- File hash and source path metadata for cache invalidation.
"""
from __future__ import annotations

import hashlib
import threading
from pathlib import Path

import numpy as np
from sentence_transformers import SentenceTransformer

from processing.resumes.extractor import ResumeData, extract
from processing.resumes.store import EnrichedResume
from utils.config import EMBED_MODEL_FALLBACKS

_embedder: SentenceTransformer | None = None
_embed_load_lock = threading.Lock()
_embed_infer_lock = threading.Lock()


def _get_embedder() -> SentenceTransformer:
    """
    Lazily load and cache the sentence embedding model.

    Tries each candidate in EMBED_MODEL_FALLBACKS in order:
    1. Local relative path  (models/bge-small-en-v1.5)
    2. HF hub identifiers   (BAAI/bge-small-en-v1.5, etc.)

    local_files_only is set only when the path exists on disk so the hub
    fallbacks still work in environments without local model downloads.
    """
    global _embedder
    if _embedder is not None:
        return _embedder

    with _embed_load_lock:
        if _embedder is not None:
            return _embedder

        last_err: Exception | None = None
        for name in EMBED_MODEL_FALLBACKS:
            try:
                is_local = Path(name).exists()
                _embedder = SentenceTransformer(name, local_files_only=is_local)
                return _embedder
            except Exception as exc:
                last_err = exc

        raise RuntimeError(
            f"Failed to load any embedding model from candidates "
            f"{EMBED_MODEL_FALLBACKS}. Last error: {last_err}"
        )


def embed(text: str) -> np.ndarray:
    """Embed a text span into a unit-normalised float32 vector."""
    embedder = _get_embedder()
    # SentenceTransformer.encode is not always safe under concurrent calls;
    # serialise to avoid stalls during multi-threaded streaming ingestion.
    with _embed_infer_lock:
        vec = embedder.encode(
            text,
            normalize_embeddings=True,
            show_progress_bar=False,
        )
    return vec.astype(np.float32)


def enrich_resume(
    candidate_id: str,
    raw_text: str,
    raw_bytes: bytes,
    source_path: str = "",
) -> EnrichedResume:
    """
    Run full enrichment for one resume file.

    BM25/ATS scoring is JD-dependent and is computed at query time, not here.
    Section vectors are produced only for non-empty extracted sections to keep
    the embedding call count proportional to resume content.
    """
    file_hash = hashlib.sha256(raw_bytes).hexdigest()
    structured: ResumeData = extract(candidate_id, raw_text)
    full_vector = embed(raw_text[:4096])

    section_vectors: dict[str, np.ndarray] = {}
    for section_name, chunk_text in structured.section_chunks.items():
        if chunk_text.strip():
            section_vectors[section_name] = embed(chunk_text[:1024])

    return EnrichedResume(
        candidate_id=candidate_id,
        structured=structured,
        full_vector=full_vector,
        section_vectors=section_vectors,
        ats_score=0.0,
        file_hash=file_hash,
        source_path=source_path,
    )
