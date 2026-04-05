"""
Thread-safe in-memory storage for enriched resumes and retrieval indexes.

Maintains:
- Candidate id -> `EnrichedResume` map.
- Dense vector matrix for cosine retrieval.
- Windowed BM25 scoring for ATS-style lexical signals.
"""
from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Optional

import numpy as np
from rank_bm25 import BM25Okapi
import re

from processing.resumes.extractor import ResumeData

def _trace(msg: str) -> None:
    """
    Optional debug logger for store operations.

    The store is read frequently (Streamlit reruns + ranker lookups), so tracing
    is opt-in to keep demos responsive and logs readable.
    """
    return


@dataclass
class EnrichedResume:
    """Fully processed resume record used by ranking and RAG layers."""
    candidate_id: str
    structured: ResumeData
    full_vector: np.ndarray
    section_vectors: dict[str, np.ndarray]
    ats_score: float = 0.0
    file_hash: str = ""
    source_path: str = ""


class VectorIndex:
    """
    Minimal in-memory dense vector index.

    This index prioritizes simplicity over ANN complexity because candidate
    counts are moderate and updates are frequent in streaming mode.
    """

    def __init__(self):
        self._lock = threading.Lock()
        # Keep ingestion updates O(1) by appending vectors and materializing the
        # (N, D) matrix only when explicitly requested.
        self._ids: list[str] = []
        self._vectors: list[np.ndarray] = []
        self._id_to_index: dict[str, int] = {}
        self._matrix: Optional[np.ndarray] = None  # (N, D) cached view
        self._dirty: bool = False

    def upsert(self, candidate_id: str, vector: np.ndarray) -> None:
        with self._lock:
            vec = np.asarray(vector, dtype=np.float32).reshape(-1)
            idx = self._id_to_index.get(candidate_id)
            if idx is not None:
                self._vectors[idx] = vec
                self._dirty = True
                return

            new_idx = len(self._ids)
            self._id_to_index[candidate_id] = new_idx
            self._ids.append(candidate_id)
            self._vectors.append(vec)
            self._dirty = True

    def remove(self, candidate_id: str) -> None:
        with self._lock:
            idx = self._id_to_index.pop(candidate_id, None)
            if idx is None:
                return

            last_idx = len(self._ids) - 1
            if idx != last_idx:
                # Swap-remove so deletion is O(1).
                last_id = self._ids[last_idx]
                self._ids[idx] = last_id
                self._vectors[idx] = self._vectors[last_idx]
                self._id_to_index[last_id] = idx

            self._ids.pop()
            self._vectors.pop()
            self._dirty = True
            if not self._ids:
                self._matrix = None
                self._dirty = False

    def __len__(self) -> int:
        with self._lock:
            return len(self._ids)

    def ids(self) -> list[str]:
        """Return a snapshot list of candidate ids in index order."""
        with self._lock:
            return list(self._ids)

    def matrix(self) -> Optional[np.ndarray]:
        """
        Return a cached dense matrix view (N, D) or None when empty.

        Materialization is lazy to keep ingestion fast; callers that never use
        the matrix will not pay the `np.vstack`/allocation cost per update.
        """
        with self._lock:
            if not self._ids:
                return None
            if self._matrix is None or self._dirty:
                self._matrix = np.vstack([v.reshape(1, -1) for v in self._vectors])
                self._dirty = False
            return self._matrix

    def topk(self, query_vector: np.ndarray, top_k: int) -> list[tuple[str, float]]:
        """
        Return top-k dense matches using exact exhaustive matrix evaluation.
        """
        if top_k <= 0:
            return []
        with self._lock:
            n = len(self._ids)
            if n == 0:
                return []

            query = np.asarray(query_vector, dtype=np.float32).reshape(-1)
            k = min(int(top_k), n)


            if not self._vectors:
                return []
            if self._matrix is None or self._dirty:
                self._matrix = np.vstack([v.reshape(1, -1) for v in self._vectors]).astype(np.float32)
                self._dirty = False
            mat = self._matrix
            scores = mat @ query
            if len(scores) <= k:
                order = np.argsort(-scores)
            else:
                top_idx = np.argpartition(scores, -k)[-k:]
                order = top_idx[np.argsort(-scores[top_idx])]
            return [(self._ids[int(idx)], float(scores[int(idx)])) for idx in order]


class ResumeStore:
    """
    Shared resume repository used by both ingestion callbacks and rankers.
    """

    def __init__(self):
        self._lock = threading.RLock()
        self._resumes: dict[str, EnrichedResume] = {}
        self.vector_index = VectorIndex()

    def upsert(self, resume: EnrichedResume) -> None:
        with self._lock:
            self._resumes[resume.candidate_id] = resume
            self.vector_index.upsert(resume.candidate_id, resume.full_vector)
            _trace(
                f"upsert candidate_id={resume.candidate_id} "
                f"skills={len(resume.structured.skills)} total={len(self._resumes)}"
            )

    def remove(self, candidate_id: str) -> None:
        with self._lock:
            self._resumes.pop(candidate_id, None)
            self.vector_index.remove(candidate_id)

    def get(self, candidate_id: str) -> Optional[EnrichedResume]:
        with self._lock:
            _trace(f"get candidate_id={candidate_id}")
            return self._resumes.get(candidate_id)

    def all(self) -> list[EnrichedResume]:
        with self._lock:
            _trace(f"all count={len(self._resumes)}")
            return list(self._resumes.values())

    def count(self) -> int:
        with self._lock:
            _trace(f"count={len(self._resumes)}")
            return len(self._resumes)

    def windowed_bm25_scores(self, candidate_ids: list[str], query_text: str) -> dict[str, float]:
        """
        Compute BM25 scores for a bounded candidate set (window), normalized to [0, 1].

        This keeps streaming updates fast:
        - No global corpus rebuilds.
        - Cost is proportional to window size (K), not total resumes (N).
        """
        def _tokens(text: str) -> list[str]:
            # Word-ish tokenization so "aws," matches "aws" and "react.js" matches "react".
            return re.findall(r"[a-z0-9]+", (text or "").lower())

        query_tokens = _tokens(query_text)
        if not candidate_ids or not query_tokens:
            return {cid: 0.0 for cid in (candidate_ids or [])}

        with self._lock:
            ids = [cid for cid in candidate_ids if cid in self._resumes]
            tokenised = [
                _tokens(
                    (self._resumes[cid].structured.raw_text or "")
                    + "\n"
                    + " ".join(self._resumes[cid].structured.skills or [])
                )
                for cid in ids
            ]

        if not ids:
            return {}

        bm25 = BM25Okapi(tokenised)
        raw_scores = bm25.get_scores(query_tokens)
        if len(raw_scores) == 0:
            return {cid: 0.0 for cid in ids}

        max_s = float(raw_scores.max())
        min_s = float(raw_scores.min())

        # BM25 can be negative and can produce steep outliers in small windows.
        # Blend min-max and rank normalization to keep ordering monotonic while
        # reducing "one candidate gets 1.0, others collapse" behavior.
        spread = max_s - min_s
        if spread > 1e-12:
            minmax = (raw_scores - min_s) / spread
        else:
            minmax = np.zeros_like(raw_scores, dtype=np.float32)

        n = len(ids)
        if n > 1:
            order = np.argsort(raw_scores)
            rank_norm = np.zeros(n, dtype=np.float32)
            for rank_idx, row_idx in enumerate(order.tolist()):
                rank_norm[row_idx] = float(rank_idx) / float(n - 1)
        else:
            rank_norm = np.ones(n, dtype=np.float32)

        blended = 0.65 * minmax + 0.35 * rank_norm
        normalised = [
            (max(0.02, float(s)) if abs(float(r)) > 1e-12 else 0.0)
            for r, s in zip(raw_scores.tolist(), blended.tolist())
        ]
        return dict(zip(ids, normalised))
