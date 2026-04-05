"""
Candidate ranking pipeline triggered by JD updates and feedback reranks.

Stages:
1. RRF fusion  : dense cosine  +  BM25 sparse  →  fused top-K window.
2. Hybrid score: weighted components + interaction terms + penalties.
3. Cross-encoder rerank: precision rerank of top-RERANK window.
4. CandidateResult assembly for UI and explainer layers.
"""
from __future__ import annotations

import heapq
import logging
import os
import re
from dataclasses import dataclass, field

import numpy as np
from sentence_transformers import CrossEncoder

from processing.jd.enrichment import prepare_jd_for_ranking
from processing.resumes.store import ResumeStore
from utils.config import TOP_K, TOP_RERANK, W_FINAL_CE, W_FINAL_HYBRID
from utils.synonym_dict import normalise_skill

logger = logging.getLogger(__name__)

_RRF_K = int(os.getenv("RRF_K", "60"))
_DENSE_POOL_MULTIPLIER = int(os.getenv("DENSE_POOL_MULTIPLIER", "3"))
_ATS_DELTA_RECOMPUTE_THRESHOLD = float(os.getenv("ATS_DELTA_RECOMPUTE_THRESHOLD", "0.05"))
_SCORE_SCALE = 100.0

# Default final-blend weights sourced from config — single source of truth.
_DEFAULT_FINAL_BLEND: dict[str, float] = {"ce": W_FINAL_CE, "hybrid": W_FINAL_HYBRID}


# ---------------------------------------------------------------------------
# Utilities
# ---------------------------------------------------------------------------

def _clip01(x: float) -> float:
    return max(0.0, min(1.0, float(x)))


def _normalise_cosine(cosine: float) -> float:
    """Map raw cosine in [-1, 1] to [0, 1]."""
    return _clip01((cosine + 1.0) / 2.0)


def _display_score(x01: float) -> float:
    """Convert internal [0,1] score to user-facing [0,100]."""
    return round(_clip01(x01) * _SCORE_SCALE, 2)


def _truncate(text: str, max_chars: int) -> str:
    return " ".join(str(text or "").split())[:max_chars]


def _candidate_pdf_name(store: ResumeStore, candidate_id: str) -> str:
    resume = store.get(candidate_id)
    if resume and resume.source_path:
        return os.path.basename(resume.source_path)
    return candidate_id


def _bm25_query_text(jd_text: str, jd_skills: set[str]) -> str:
    return (jd_text or "") + "\n" + " ".join(sorted(jd_skills or set()))


def _normalise_final_blend(weights: dict[str, float] | None) -> dict[str, float]:
    raw = dict(_DEFAULT_FINAL_BLEND)
    if isinstance(weights, dict):
        if "ce" in weights:
            raw["ce"] = float(weights["ce"])
        if "hybrid" in weights:
            raw["hybrid"] = float(weights["hybrid"])
    ce = _clip01(raw["ce"])
    hy = _clip01(raw["hybrid"])
    total = ce + hy
    if total <= 1e-12:
        return dict(_DEFAULT_FINAL_BLEND)
    return {"ce": ce / total, "hybrid": hy / total}


# ---------------------------------------------------------------------------
# Cross-encoder
# ---------------------------------------------------------------------------

_CROSS_ENCODER_NAME = os.getenv("CROSS_ENCODER_MODEL", "models/cross-encoder-stsb-roberta-base")
_cross_encoder: CrossEncoder | None = None
_cross_encoder_tried = False


def _get_cross_encoder() -> CrossEncoder | None:
    global _cross_encoder, _cross_encoder_tried
    if _cross_encoder_tried:
        return _cross_encoder
    _cross_encoder_tried = True
    try:
        _cross_encoder = CrossEncoder(_CROSS_ENCODER_NAME, local_files_only=True)
    except Exception as exc:
        logger.warning(
            "Cross-encoder unavailable, falling back to hybrid score ranking. "
            "model=%s error=%s", _CROSS_ENCODER_NAME, exc,
        )
        _cross_encoder = None
    return _cross_encoder


def _normalise_ce_score(raw: float) -> float:
    try:
        s = float(raw)
    except Exception:
        return 0.0
    if 0.0 <= s <= 1.0:
        return s
    if -20.0 <= s <= 20.0:
        return float(1.0 / (1.0 + np.exp(-s)))
    return 1.0 if s > 0.0 else 0.0


def _build_ce_pair(jd_text: str, resume) -> tuple[str, str]:
    """Build richer CE text pairs to reduce score ties from similar headers."""
    jd_compact = _truncate(jd_text, 1200)
    skills = ", ".join((resume.structured.skills or [])[:30])
    chunks = getattr(resume.structured, "section_chunks", {}) or {}
    candidate_text = (
        f"skills: {skills}\n"
        f"skills_section: {_truncate(chunks.get('skills', ''), 700)}\n"
        f"experience_section: {_truncate(chunks.get('experience', ''), 900)}\n"
        f"resume_preview: {_truncate(resume.structured.raw_text, 1000)}"
    )
    return jd_compact, candidate_text


# ---------------------------------------------------------------------------
# CandidateResult dataclass
# ---------------------------------------------------------------------------

@dataclass
class CandidateResult:
    """Complete scoring payload for one ranked candidate."""
    rank: int
    candidate_id: str
    name: str
    cosine_score: float
    jaccard_score: float
    exp_score: float
    ats_score: float
    hybrid_score: float
    cross_encoder_score: float
    final_score: float
    skills: list[str]
    experience_years: float
    education: str
    extraction_tier: int
    matched_jd_skills: list[str] = field(default_factory=list)
    missing_jd_skills: list[str] = field(default_factory=list)
    rag_explanation: dict = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Skill matching helpers
# ---------------------------------------------------------------------------

_SKILL_STOPWORDS = {
    "operator", "operators", "experience", "experienced",
    "training", "trained", "skill", "skills", "knowledge",
    "certified", "certificate",
}


def _singularize(token: str) -> str:
    t = (token or "").strip().lower()
    if len(t) <= 3:
        return t
    if t.endswith("ies") and len(t) > 4:
        return t[:-3] + "y"
    if t.endswith("s") and not t.endswith("ss"):
        return t[:-1]
    return t


def _normalise_skill_phrase(skill: str) -> str:
    base = normalise_skill(str(skill or ""))
    tokens = re.findall(r"[a-z0-9#+./-]+", base.lower())
    tokens = [_singularize(t) for t in tokens if t and t not in _SKILL_STOPWORDS]
    return " ".join(tokens) if tokens else ""


def _soft_skill_match(a_raw: str, b_raw: str) -> bool:
    a, b = _normalise_skill_phrase(a_raw), _normalise_skill_phrase(b_raw)
    if not a or not b:
        return False
    if a == b:
        return True
    a_tok, b_tok = set(a.split()), set(b.split())
    return bool(a_tok) and bool(b_tok) and (
        a_tok.issubset(b_tok) or b_tok.issubset(a_tok)
    )


def _soft_overlap_sets(
    jd_skills: set[str], candidate_skills: set[str]
) -> tuple[set[str], set[str]]:
    matched_jd: set[str] = set()
    matched_cand: set[str] = set()
    for js in jd_skills:
        for cs in candidate_skills:
            if _soft_skill_match(js, cs):
                matched_jd.add(js)
                matched_cand.add(cs)
                break
    return matched_jd, matched_cand


# ---------------------------------------------------------------------------
# Component scoring helpers
# ---------------------------------------------------------------------------

def _skills_section_cosine(resume, jd_vector: np.ndarray) -> float | None:
    vec = resume.section_vectors.get("skills")
    if vec is None:
        return None
    return _normalise_cosine(float(np.dot(vec, jd_vector)))


def _resume_skill_focus_vector(resume) -> np.ndarray:
    sec = (getattr(resume, "section_vectors", {}) or {}).get("skills")
    if sec is None:
        return resume.full_vector
    norm = float(np.linalg.norm(sec))
    return (sec / max(norm, 1e-12)).astype(np.float32)


def _semantic_skill_score(
    resume,
    jd_skill_vector: np.ndarray | None,
    jd_vector: np.ndarray | None,
) -> float:
    if jd_skill_vector is not None:
        raw = float(np.dot(_resume_skill_focus_vector(resume), jd_skill_vector))
        return _normalise_cosine(raw)
    if jd_vector is not None:
        sec = _skills_section_cosine(resume, jd_vector)
        if sec is not None:
            return sec
        return _normalise_cosine(float(np.dot(resume.full_vector, jd_vector)))
    return 0.0


def _exp_score(candidate_exp: float, required_exp: float) -> float:
    cand = max(0.0, float(candidate_exp or 0.0))
    req  = max(0.0, float(required_exp or 0.0))
    if req <= 0.0:
        return _clip01(0.35 + min(cand, 12.0) / 20.0)
    scale    = max(1.0, req * 0.4)
    logistic = 1.0 / (1.0 + float(np.exp(-(cand - req) / scale)))
    ratio    = min(cand / max(req, 1e-6), 2.0) / 2.0
    return _clip01(0.70 * logistic + 0.30 * ratio)


def _compute_component_scores(
    resume,
    jd_skills: set[str],
    min_exp: float,
    ats_score: float | None = None,
    jd_skill_vector: np.ndarray | None = None,
    jd_vector: np.ndarray | None = None,
) -> dict[str, float]:
    semantic_skill = _semantic_skill_score(
        resume, jd_skill_vector=jd_skill_vector, jd_vector=jd_vector
    )
    ats_raw = resume.ats_score if ats_score is None else float(ats_score)
    # Blend ATS with semantic skill alignment to reduce lexical outliers.
    ats = _clip01(0.75 * _clip01(ats_raw) + 0.25 * semantic_skill)
    coverage = semantic_skill if jd_skills else 1.0
    return {
        "jaccard":  semantic_skill,
        "exp":      _exp_score(resume.structured.experience_years, min_exp),
        "ats":      ats,
        "coverage": _clip01(coverage),
    }


def _compute_hybrid_score(
    cosine: float,
    skill_match: float,
    exp: float,
    ats: float,
    skill_coverage: float,
    weights: dict[str, float],
) -> float:
    base = (
        weights["cosine"]  * cosine
        + weights["jaccard"] * skill_match
        + weights["exp"]     * exp
        + weights["ats"]     * ats
    )
    semantic_skill_synergy = float(np.sqrt(max(cosine, 0.0) * max(skill_coverage, 0.0)))
    ats_semantic_synergy   = float(np.sqrt(max(ats, 0.0)    * max(cosine, 0.0)))
    missing_penalty        = (1.0 - skill_coverage) ** 2 * 0.20
    exp_penalty            = max(0.0, 0.45 - exp) * 0.12

    return _clip01(
        0.62 * base
        + 0.20 * semantic_skill_synergy
        + 0.10 * skill_coverage
        + 0.08 * ats_semantic_synergy
        - missing_penalty
        - exp_penalty
    )


# ---------------------------------------------------------------------------
# Retrieval: dense cosine + BM25 → RRF fusion
# ---------------------------------------------------------------------------

def _rrf_fuse(
    dense: list[tuple[str, float]],
    sparse_by_id: dict[str, float],
    top_k: int,
    rrf_k: int = _RRF_K,
) -> list[tuple[str, float]]:
    if not dense:
        return []
    dense_ids    = [cid for cid, _ in dense]
    dense_cos    = {cid: cos for cid, cos in dense}
    sparse_order = sorted(dense_ids, key=lambda cid: sparse_by_id.get(cid, 0.0), reverse=True)

    rrf: dict[str, float] = {}
    for rank, cid in enumerate(dense_ids, 1):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank)
    for rank, cid in enumerate(sparse_order, 1):
        rrf[cid] = rrf.get(cid, 0.0) + 1.0 / (rrf_k + rank)

    fused = sorted(dense_ids, key=lambda cid: rrf.get(cid, 0.0), reverse=True)[:top_k]
    return [(cid, dense_cos[cid]) for cid in fused]


def compute_cosine_topk(
    jd_vector: np.ndarray,
    store: ResumeStore,
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    """Return top-k dense cosine candidates from the current store."""
    return store.vector_index.topk(jd_vector, top_k=top_k)


def compute_rrf_topk(
    jd_text: str,
    jd_vector: np.ndarray,
    jd_skills: set[str],
    store: ResumeStore,
    top_k: int = TOP_K,
    dense_pool_k: int | None = None,
) -> tuple[list[tuple[str, float]], dict[str, float], list[tuple[str, float]]]:
    """
    Dense pool → BM25 scores → RRF fusion.

    Returns:
        fused_topk      : [(candidate_id, raw_dense_cosine)]
        sparse_by_id    : BM25 scores for the dense pool
        dense_pool      : raw dense ranking (wider than fused_topk)
    """
    pool_k = dense_pool_k or max(top_k, top_k * _DENSE_POOL_MULTIPLIER)
    dense_pool = compute_cosine_topk(jd_vector, store, top_k=pool_k)
    sparse = store.windowed_bm25_scores(
        candidate_ids=[cid for cid, _ in dense_pool],
        query_text=_bm25_query_text(jd_text, jd_skills),
    )
    fused = _rrf_fuse(dense_pool, sparse, top_k=top_k)
    return fused, sparse, dense_pool


def fuse_topk_window_rrf(
    dense_topk: list[tuple[str, float]],
    sparse_by_id: dict[str, float],
    top_k: int = TOP_K,
) -> list[tuple[str, float]]:
    """Fuse a bounded dense window with existing sparse scores via RRF."""
    return _rrf_fuse(dense_topk, sparse_by_id, top_k=top_k)


# ---------------------------------------------------------------------------
# Hybrid ranking
# ---------------------------------------------------------------------------

def rank_by_hybrid(
    cosine_ranking: list[tuple[str, float]],
    store: ResumeStore,
    jd_skills: set[str],
    min_exp: float,
    weights: dict[str, float],
    jd_vector: np.ndarray | None = None,
    jd_skill_vector: np.ndarray | None = None,
    ats_scores_by_id: dict[str, float] | None = None,
) -> list[tuple[float, str, dict]]:
    """Compute hybrid scores for all candidates in cosine_ranking."""
    scored: list[tuple[float, str, dict]] = []
    for cid, raw_cos in cosine_ranking:
        resume = store.get(cid)
        if resume is None:
            continue
        comps     = _compute_component_scores(
            resume, jd_skills, min_exp,
            ats_score=(ats_scores_by_id.get(cid) if ats_scores_by_id else None),
            jd_skill_vector=jd_skill_vector,
            jd_vector=jd_vector,
        )
        full_cos  = _normalise_cosine(raw_cos)
        sec_cos   = _skills_section_cosine(resume, jd_vector) if jd_vector is not None else None
        sem_cos   = (0.7 * full_cos + 0.3 * sec_cos) if sec_cos is not None else full_cos
        h_score   = _compute_hybrid_score(
            cosine=sem_cos,
            skill_match=comps["jaccard"],
            exp=comps["exp"],
            ats=comps["ats"],
            skill_coverage=comps["coverage"],
            weights=weights,
        )
        scored.append((
            h_score, cid, {
                "cosine_raw":           raw_cos,
                "cosine":               sem_cos,
                "skills_section_cosine": sec_cos if sec_cos is not None else -1.0,
                "jaccard":              comps["jaccard"],
                "exp":                  comps["exp"],
                "ats":                  comps["ats"],
                "coverage":             comps["coverage"],
            },
        ))
    scored.sort(key=lambda x: x[0], reverse=True)
    return scored


def build_hybrid_topk(
    cosine_topk: list[tuple[str, float]],
    store: ResumeStore,
    jd_skills: set[str],
    min_exp: float,
    weights: dict[str, float],
    jd_vector: np.ndarray | None = None,
    jd_skill_vector: np.ndarray | None = None,
    ats_scores_by_id: dict[str, float] | None = None,
) -> list[tuple[float, str, dict]]:
    return rank_by_hybrid(
        cosine_ranking=cosine_topk,
        store=store,
        jd_skills=jd_skills,
        min_exp=min_exp,
        weights=weights,
        jd_vector=jd_vector,
        jd_skill_vector=jd_skill_vector,
        ats_scores_by_id=ats_scores_by_id,
    )


def update_hybrid_topk_incremental(
    previous_hybrid_topk: list[tuple[float, str, dict]],
    previous_cosine_topk: list[tuple[float, str]],
    updated_cosine_topk: list[tuple[float, str]],
    store: ResumeStore,
    jd_skills: set[str],
    min_exp: float,
    weights: dict[str, float],
    jd_vector: np.ndarray | None = None,
    jd_skill_vector: np.ndarray | None = None,
    updated_candidate_id: str | None = None,
    ats_scores_by_id: dict[str, float] | None = None,
) -> list[tuple[float, str, dict]]:
    """
    Refresh hybrid list after a cosine top-k membership change.

    Only recomputes scores for:
    - Candidates newly entering the top-k window.
    - The specific updated candidate (if still in window).
    - All candidates if ATS scores shifted materially (delta > threshold).
    All others retain their cached hybrid score and components.
    """
    # Heap format: (cos, cid) — unpack accordingly. Filter out placeholders.
    updated_cos_by_id = {cid: cos for cos, cid in updated_cosine_topk if cid}
    previous_ids      = {cid for _, cid in previous_cosine_topk if cid}
    updated_ids       = set(updated_cos_by_id)
    entered_ids       = updated_ids - previous_ids

    recompute = set(entered_ids)
    if updated_candidate_id and updated_candidate_id in updated_ids:
        recompute.add(updated_candidate_id)

    prev_by_id = {cid: (score, comps)
                  for score, cid, comps in previous_hybrid_topk}

    # Escalate to full window recompute if any cached ATS score shifted materially.
    if ats_scores_by_id is not None:
        for cid in updated_ids - recompute:
            prev = prev_by_id.get(cid)
            if prev is None:
                continue
            old_ats = float(prev[1].get("ats", 0.0))
            new_ats = float(ats_scores_by_id.get(cid, old_ats))
            if abs(new_ats - old_ats) > _ATS_DELTA_RECOMPUTE_THRESHOLD:
                recompute = set(updated_ids)
                break

    refreshed: list[tuple[float, str, dict]] = []
    for cid in updated_ids:
        if cid in prev_by_id and cid not in recompute:
            score, comps = prev_by_id[cid]
            refreshed.append((score, cid, comps))
            continue

        resume = store.get(cid)
        if resume is None:
            continue
        raw_cos = updated_cos_by_id.get(cid)
        if raw_cos is None:
            continue

        comps   = _compute_component_scores(
            resume, jd_skills, min_exp,
            ats_score=(ats_scores_by_id.get(cid) if ats_scores_by_id else None),
            jd_skill_vector=jd_skill_vector,
            jd_vector=jd_vector,
        )
        full_cos = _normalise_cosine(raw_cos)
        sec_cos  = _skills_section_cosine(resume, jd_vector) if jd_vector is not None else None
        sem_cos  = (0.7 * full_cos + 0.3 * sec_cos) if sec_cos is not None else full_cos
        h_score  = _compute_hybrid_score(
            cosine=sem_cos,
            skill_match=comps["jaccard"],
            exp=comps["exp"],
            ats=comps["ats"],
            skill_coverage=comps["coverage"],
            weights=weights,
        )
        refreshed.append((
            h_score, cid, {
                "cosine_raw":           raw_cos,
                "cosine":               sem_cos,
                "skills_section_cosine": sec_cos if sec_cos is not None else -1.0,
                "jaccard":              comps["jaccard"],
                "exp":                  comps["exp"],
                "ats":                  comps["ats"],
                "coverage":             comps["coverage"],
            },
        ))

    refreshed.sort(key=lambda x: x[0], reverse=True)
    return refreshed


# ---------------------------------------------------------------------------
# Cross-encoder rerank
# ---------------------------------------------------------------------------

def rerank_with_cross_encoder(
    jd_text: str,
    candidate_ids: list[str],
    store: ResumeStore,
    existing_scores: dict[str, float] | None = None,
    force_ids: set[str] | None = None,
) -> dict[str, float]:
    """Return {candidate_id: normalised_score}. Empty dict when CE unavailable."""
    ce = _get_cross_encoder()
    if ce is None or not candidate_ids:
        return {}

    cached  = {cid: _clip01(float(s)) for cid, s in (existing_scores or {}).items()}
    force   = set(force_ids or set())
    to_run  = [cid for cid in candidate_ids if cid not in cached or cid in force]

    valid_ids: list[str] = []
    pairs: list[tuple[str, str]] = []
    for cid in to_run:
        resume = store.get(cid)
        if resume is None:
            continue
        valid_ids.append(cid)
        pairs.append(_build_ce_pair(jd_text, resume))

    if not pairs:
        return {cid: cached[cid] for cid in candidate_ids if cid in cached}

    try:
        raw_scores = ce.predict(pairs)
        new_scores = {
            cid: _normalise_ce_score(float(s))
            for cid, s in zip(valid_ids, raw_scores)
        }
        merged = {cid: cached[cid] for cid in candidate_ids if cid in cached}
        merged.update(new_scores)
        return merged
    except Exception as exc:
        logger.warning("Cross-encoder prediction failed: %s", exc)
        return {cid: cached[cid] for cid in candidate_ids if cid in cached}


# ---------------------------------------------------------------------------
# Pipeline entry points
# ---------------------------------------------------------------------------

# ---------------------------------------------------------------------------
# Cosine heap utilities
# ---------------------------------------------------------------------------

def cosine_list_to_heap(cosine_list: list[tuple[str, float]]) -> list[tuple[float, str]]:
    """
    Convert a flat retrieval list [(cid, cos), ...] into a min-heap
    keyed by cosine score [(cos, cid), ...].  Heap root (index 0) is
    always the *weakest* candidate — O(1) eviction-decision lookup.
    """
    heap = [(cos, cid) for cid, cos in cosine_list]
    heapq.heapify(heap)
    return heap


def cosine_heap_to_list(heap: list[tuple[float, str]]) -> list[tuple[str, float]]:
    """
    Convert a min-heap [(cos, cid), ...] back to a retrieval list
    [(cid, cos), ...] sorted highest-score first.
    """
    return [(cid, cos) for cos, cid in sorted(heap, reverse=True)]


def insert_candidate_into_topk(
    cosine_heap: list[tuple[float, str]],
    candidate_id: str,
    raw_cosine: float,
    top_k: int = TOP_K,
) -> list[tuple[float, str]]:
    """
    Insert or update a candidate in the min-heap cosine top-K window.

    Heap format: [(cosine_score, candidate_id), ...] — Python's heapq is a
    min-heap, so index 0 holds the *weakest* entry for O(1) eviction checks.

    Complexity:
      - Candidate NOT in heap, heap not full:   heappush     → O(log K)
      - Candidate NOT in heap, heap full,
        new score > heap-min:                   heapreplace  → O(log K)
      - Candidate NOT in heap, below heap-min:  no-op        → O(1)
      - Candidate already in heap:              filter+heapify+push → O(K)
        (unavoidable without lazy-deletion, but K ≤ 60 is a small constant)

    All paths are independent of N (total number of resumes).
    """
    # Check membership — O(K), K is a small constant (≤ 60).
    in_heap = any(cid == candidate_id for _, cid in cosine_heap)

    if in_heap:
        # Remove stale entry then re-insert with updated score.
        new_heap = [(cos, cid) for cos, cid in cosine_heap if cid != candidate_id]
        heapq.heapify(new_heap)                                    # O(K)
        heapq.heappush(new_heap, (raw_cosine, candidate_id))       # O(log K)
        return new_heap

    # Candidate is new to the window.
    new_heap = list(cosine_heap)                                    # shallow copy
    if len(new_heap) < top_k:
        heapq.heappush(new_heap, (raw_cosine, candidate_id))        # O(log K)
    elif raw_cosine > new_heap[0][0]:                               # O(1) — beat min
        heapq.heapreplace(new_heap, (raw_cosine, candidate_id))     # O(log K)
    # else: below weakest entry — heap unchanged, O(1)
    return new_heap


def _assemble_results(
    hybrid_ranking: list[tuple[float, str, dict]],
    store: ResumeStore,
    jd_text: str,
    jd_skills: set[str],
    final_blend_weights: dict[str, float] | None,
    existing_ce_scores: dict[str, float] | None = None,
    force_ce_ids: set[str] | None = None,
) -> tuple[list[CandidateResult], dict[str, float]]:
    """
    Shared assembly: cross-encoder rerank + CandidateResult construction.

    Returns (results_sorted_desc, ce_scores_map).
    """
    if not hybrid_ranking:
        return [], {}

    top_rerank = hybrid_ranking[:TOP_RERANK]
    rerank_ids = [cid for _, cid, _ in top_rerank]
    ce_scores  = rerank_with_cross_encoder(
        jd_text, rerank_ids, store,
        existing_scores=existing_ce_scores,
        force_ids=force_ce_ids,
    )
    blend = _normalise_final_blend(final_blend_weights)

    results: list[CandidateResult] = []
    for h_score, cid, comps in top_rerank:
        resume = store.get(cid)
        if resume is None:
            continue
        ce_score    = ce_scores.get(cid, h_score)
        final_score = _clip01(blend["ce"] * ce_score + blend["hybrid"] * h_score)

        candidate_skills = set(resume.structured.skills)
        matched_jd, _ = _soft_overlap_sets(jd_skills, candidate_skills)
        matched = sorted(matched_jd)
        missing = sorted(jd_skills - matched_jd)

        results.append(CandidateResult(
            rank=0,
            candidate_id=cid,
            name=_candidate_pdf_name(store, cid),
            cosine_score=_display_score(comps["cosine"]),
            jaccard_score=_display_score(comps["jaccard"]),
            exp_score=_display_score(comps["exp"]),
            ats_score=_display_score(comps["ats"]),
            hybrid_score=_display_score(h_score),
            cross_encoder_score=_display_score(ce_score),
            final_score=_display_score(final_score),
            skills=resume.structured.skills,
            experience_years=resume.structured.experience_years,
            education=resume.structured.education,
            extraction_tier=resume.structured.extraction_tier,
            matched_jd_skills=matched,
            missing_jd_skills=missing,
        ))

    results.sort(key=lambda r: r.final_score, reverse=True)
    for i, row in enumerate(results):
        row.rank = i + 1
    return results, ce_scores


def run_query_from_hybrid_ranking(
    jd_text: str,
    hybrid_ranking: list[tuple[float, str, dict]],
    store: ResumeStore,
    jd_skills: set[str],
    print_lists: bool = False,
    existing_ce_scores: dict[str, float] | None = None,
    force_ce_ids: set[str] | None = None,
    return_ce_scores: bool = False,
    final_blend_weights: dict[str, float] | None = None,
) -> tuple[list[CandidateResult], dict[str, float]] | list[CandidateResult]:
    """
    Continue ranking from a precomputed sorted hybrid ranking list.

    When return_ce_scores=True returns (results, ce_scores_map).
    When return_ce_scores=False returns results only.
    """
    results, ce_scores = _assemble_results(
        hybrid_ranking=hybrid_ranking,
        store=store,
        jd_text=jd_text,
        jd_skills=jd_skills,
        final_blend_weights=final_blend_weights,
        existing_ce_scores=existing_ce_scores,
        force_ce_ids=force_ce_ids,
    )
    if return_ce_scores:
        return results, ce_scores
    return results


def run_query_from_cosine_topk(
    jd_text: str,
    cosine_topk: list[tuple[str, float]],
    store: ResumeStore,
    weights: dict[str, float],
    jd_skills: set[str],
    min_exp: float,
    jd_vector: np.ndarray | None = None,
    jd_skill_vector: np.ndarray | None = None,
    final_blend_weights: dict[str, float] | None = None,
) -> list[CandidateResult]:
    if not cosine_topk:
        return []
    ats = store.windowed_bm25_scores(
        candidate_ids=[cid for cid, _ in cosine_topk],
        query_text=_bm25_query_text(jd_text, jd_skills),
    )
    hybrid = build_hybrid_topk(
        cosine_topk=cosine_topk,
        store=store,
        jd_skills=jd_skills,
        min_exp=min_exp,
        weights=weights,
        jd_vector=jd_vector,
        jd_skill_vector=jd_skill_vector,
        ats_scores_by_id=ats,
    )
    results, _ = _assemble_results(
        hybrid_ranking=hybrid,
        store=store,
        jd_text=jd_text,
        jd_skills=jd_skills,
        final_blend_weights=final_blend_weights,
    )
    return results


def score_single_candidate(
    jd_text: str,
    candidate_id: str,
    store: ResumeStore,
    weights: dict[str, float],
    jd_vector: np.ndarray | None = None,
    jd_skills: set[str] | None = None,
    min_exp: float | None = None,
    jd_skill_vector: np.ndarray | None = None,
) -> CandidateResult | None:
    """Score one candidate against JD using the same component logic as batch flow."""
    resume = store.get(candidate_id)
    if resume is None:
        return None

    if any(v is None for v in (jd_vector, jd_skills, min_exp, jd_skill_vector)):
        jd_vector, jd_skills, min_exp, jd_skill_vector = prepare_jd_for_ranking(jd_text)

    raw_cos  = float(np.dot(resume.full_vector, jd_vector))
    cos_norm = _normalise_cosine(raw_cos)
    sec_cos  = _skills_section_cosine(resume, jd_vector)
    sem_cos  = (0.7 * cos_norm + 0.3 * sec_cos) if sec_cos is not None else cos_norm

    comps   = _compute_component_scores(
        resume, jd_skills, min_exp,
        jd_skill_vector=jd_skill_vector,
        jd_vector=jd_vector,
    )
    h_score = _compute_hybrid_score(
        cosine=sem_cos,
        skill_match=comps["jaccard"],
        exp=comps["exp"],
        ats=comps["ats"],
        skill_coverage=comps["coverage"],
        weights=weights,
    )
    ce_map   = rerank_with_cross_encoder(jd_text, [candidate_id], store)
    ce_score = ce_map.get(candidate_id, h_score)

    candidate_skills = set(resume.structured.skills)
    matched_jd, _ = _soft_overlap_sets(jd_skills, candidate_skills)

    return CandidateResult(
        rank=0,
        candidate_id=candidate_id,
        name=_candidate_pdf_name(store, candidate_id),
        cosine_score=_display_score(sem_cos),
        jaccard_score=_display_score(comps["jaccard"]),
        exp_score=_display_score(comps["exp"]),
        ats_score=_display_score(comps["ats"]),
        hybrid_score=_display_score(h_score),
        cross_encoder_score=_display_score(ce_score),
        final_score=_display_score(_clip01(
            _DEFAULT_FINAL_BLEND["ce"] * ce_score + _DEFAULT_FINAL_BLEND["hybrid"] * h_score
        )),
        skills=resume.structured.skills,
        experience_years=resume.structured.experience_years,
        education=resume.structured.education,
        extraction_tier=resume.structured.extraction_tier,
        matched_jd_skills=sorted(matched_jd),
        missing_jd_skills=sorted(jd_skills - matched_jd),
    )


def run_query(
    jd_text: str,
    store: ResumeStore,
    weights: dict[str, float],
) -> list[CandidateResult]:
    """Full retrieval + hybrid + cross-encoder pipeline for a JD."""
    if store.count() == 0:
        return []
    jd_vec, jd_skills, min_exp, jd_skill_vec = prepare_jd_for_ranking(jd_text)
    cosine_topk, _, _ = compute_rrf_topk(
        jd_text=jd_text,
        jd_vector=jd_vec,
        jd_skills=jd_skills,
        store=store,
        top_k=TOP_K,
    )
    return run_query_from_cosine_topk(
        jd_text=jd_text,
        cosine_topk=cosine_topk,
        store=store,
        weights=weights,
        jd_skills=jd_skills,
        min_exp=min_exp,
        jd_vector=jd_vec,
        jd_skill_vector=jd_skill_vec,
    )
