"""
End-to-end Pathway orchestration for ingestion, ranking, and explanations.

Reactive branches:
- Resume events  → parse → enrich → upsert store
                 → INCREMENTAL rerank only when resume enters/displaces top-K.
- JD events      → parse → full rerank → RAG explanations → shared state.
- Feedback events→ weight update → full rerank (reusing cached explanations) → state.

`pw.run()` runs continuously inside the background daemon thread started from main.py.

Key design changes vs original:
- _run_full_rerank() is a single shared helper used by JD, feedback AND bootstrap paths.
  No more duplicated 80-line blocks.
- Resume events use true incremental path: only trigger a full rerank when the new
  resume's cosine score displaces something already in the cached top-K window.
- The JD fail-safe poller and Pathway JD stream are coordinated via a fingerprint
  check so they never double-fire for the same JD content.
- Feedback rerank reuses cached RAG explanations when the explanation window is stable.
"""
from __future__ import annotations

import hashlib
import logging
import os
import threading
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pathway as pw

from pipeline.ingestion import create_streams, keep_only_file, clear_feedback_files
from processing.document_processing import (
    parse_file_bytes_to_text,
    metadata_path,
    metadata_modified_at,
)
from processing.resumes.enrichment import enrich_resume, embed
from processing.jd.enrichment import prepare_jd_for_ranking
from ranking.query_pipeline import (
    compute_cosine_topk,
    compute_rrf_topk,
    build_hybrid_topk,
    update_hybrid_topk_incremental,
    insert_candidate_into_topk,
    cosine_list_to_heap,
    cosine_heap_to_list,
    run_query_from_hybrid_ranking,
    score_single_candidate,
    CandidateResult,
)
from ranking.weight_updater import WeightUpdater
from rag.explainer import explain_top_candidates
from processing.resumes.store import ResumeStore
from utils.config import TOP_K, TOP_RAG, TOP_RERANK, JD_DIR, RESUME_DIR

logger = logging.getLogger(__name__)

_DEBUG_PIPELINE = os.getenv("DEBUG_PIPELINE", "0").lower() in {"1", "true", "yes"}
_JD_FAILSAFE_POLL = os.getenv("JD_FAILSAFE_POLL", "1").lower() in {"1", "true", "yes"}


# ---------------------------------------------------------------------------
# Shared state
# ---------------------------------------------------------------------------

def _jd_fingerprint(jd_text: str) -> str:
    return hashlib.sha256((jd_text or "").encode("utf-8")).hexdigest()


@dataclass
class ActiveJDCache:
    """Precomputed JD artifacts for the currently active query context."""
    text: str
    vector: object            # np.ndarray
    skill_vector: object      # np.ndarray | None
    skills: set[str]
    min_exp: float
    modified_at: int


class RankingState:
    """
    Thread-safe handoff object between background pipeline and Streamlit UI.

    Stores:
    - Latest ranked results for the active JD.
    - Cached cosine/hybrid windows for incremental resume-event reranks.
    - RAG explanation cache keyed by (candidate_id, jd_fp, file_hash).
    - Cross-encoder score cache keyed by candidate_id.
    """

    def __init__(self):
        self._lock     = threading.RLock()
        self._rag_lock = threading.RLock()
        self._ready    = threading.Event()

        self.results: list[CandidateResult] = []
        self.current_jd: str = ""
        self.current_jd_modified_at: int = 0
        self.current_jd_fingerprint: str = ""
        self.current_jd_skills: set[str] = set()
        self.active_jd_cache: ActiveJDCache | None = None

        # Cached windows for incremental resume reranks.
        # cosine_topk is a min-heap [(cosine_score, candidate_id), ...] so that
        # the weakest entry is always at index 0 for O(1) eviction decisions.
        self.cosine_topk: list[tuple[float, str]] = [(0.0, "")] * TOP_K
        self.hybrid_topk: list[tuple[float, str, dict]] = [(0.0, "", "")] * TOP_K

        # RAG explanation cache: candidate_id → {jd_fp, file_hash, payload}
        self.rag_by_candidate: dict[str, dict] = {
            f"id_{i}": {} for i in range(TOP_RAG)
        }
        self.rag_ids: list[str] = [""] * TOP_RAG
   

        # Cross-encoder cache: candidate_id → normalised score
        self.cross_encoder_ids: list[str] = [""] * TOP_RERANK
        self.cross_encoder_scores: dict[str, float] = {
            f"id_{i}": 0.0 for i in range(TOP_RERANK)
        }

        self.weight_history: list[dict] = []

    # ------------------------------------------------------------------
    # Result publishing
    # ------------------------------------------------------------------

    def update_results(
        self,
        results: list[CandidateResult],
        jd_text: str,
        jd_skills: set[str],
        jd_modified_at: int | None = None,
    ) -> None:
        with self._lock:
            self.results = list(results)
            self.current_jd = jd_text
            if jd_modified_at is not None:
                self.current_jd_modified_at = int(jd_modified_at)
            self.current_jd_skills = set(jd_skills or set())
            self._ready.set()

    def get_results(self) -> list[CandidateResult]:
        with self._lock:
            return list(self.results)

    def wait_ready(self, timeout: float = 30.0) -> bool:
        return self._ready.wait(timeout=timeout)

    # ------------------------------------------------------------------
    # Active JD cache
    # ------------------------------------------------------------------

    def set_active_jd_cache(self, cache: ActiveJDCache) -> None:
        """Replace JD artifacts and invalidate all downstream caches."""
        with self._lock:
            self.active_jd_cache            = cache
            self.current_jd                 = cache.text
            self.current_jd_modified_at     = int(cache.modified_at)
            self.current_jd_fingerprint     = _jd_fingerprint(cache.text)
            self.current_jd_skills          = set(cache.skills)
            self.cosine_topk                = []
            self.hybrid_topk                = []
            self.cross_encoder_ids          = []
            self.cross_encoder_scores       = {}
        with self._rag_lock:
            self.rag_by_candidate.clear()
        with self._lock:
            self.rag_ids = []

    def get_active_jd_cache(self) -> ActiveJDCache | None:
        with self._lock:
            return self.active_jd_cache

    def get_current_jd_fingerprint(self) -> str:
        with self._lock:
            return str(self.current_jd_fingerprint or "")

    def get_current_jd_modified_at(self) -> int:
        with self._lock:
            return int(self.current_jd_modified_at)

    # ------------------------------------------------------------------
    # Cosine / hybrid window cache
    # ------------------------------------------------------------------

    def set_cosine_topk(self, topk: list[tuple[float, str]]) -> None:
        with self._lock:
            self.cosine_topk = list(topk)

    def get_cosine_topk(self) -> list[tuple[float, str]]:
        with self._lock:
            return list(self.cosine_topk)

    def set_hybrid_topk(self, topk: list[tuple[float, str, dict]]) -> None:
        with self._lock:
            self.hybrid_topk = list(topk)

    def get_hybrid_topk(self) -> list[tuple[float, str, dict]]:
        with self._lock:
            return list(self.hybrid_topk)

    # ------------------------------------------------------------------
    # Cross-encoder cache
    # ------------------------------------------------------------------

    def set_cross_encoder_window(
        self, ids: list[str], scores: dict[str, float]
    ) -> None:
        id_list = list(ids or [])
        pruned  = {cid: float(scores[cid]) for cid in id_list if cid in scores}
        with self._lock:
            self.cross_encoder_ids    = id_list
            self.cross_encoder_scores = pruned

    def get_cross_encoder_scores(self) -> dict[str, float]:
        with self._lock:
            return dict(self.cross_encoder_scores)

    def get_cross_encoder_ids(self) -> list[str]:
        with self._lock:
            return list(self.cross_encoder_ids)

    # ------------------------------------------------------------------
    # RAG explanation cache
    # ------------------------------------------------------------------

    def rag_lock(self):
        return self._rag_lock

    def get_cached_rag(
        self, candidate_id: str, jd_fp: str, file_hash: str
    ) -> dict | None:
        with self._rag_lock:
            row = self.rag_by_candidate.get(candidate_id)
            if not row:
                return None
            if row.get("jd_fp") != jd_fp or row.get("file_hash") != file_hash:
                return None
            payload = row.get("payload")
            return dict(payload) if isinstance(payload, dict) else None

    def set_cached_rag(
        self, candidate_id: str, jd_fp: str, file_hash: str, payload: dict
    ) -> None:
        with self._rag_lock:
            self.rag_by_candidate[candidate_id] = {
                "jd_fp":    jd_fp,
                "file_hash": file_hash,
                "payload":  dict(payload or {}),
            }

    def set_rag_window(self, ids: list[str]) -> None:
        id_list = list(ids or [])
        with self._lock:
            self.rag_ids = id_list
        with self._rag_lock:
            self.rag_by_candidate = {
                cid: self.rag_by_candidate[cid]
                for cid in id_list
                if cid in self.rag_by_candidate
            }

    def get_rag_ids(self) -> list[str]:
        with self._lock:
            return list(self.rag_ids)


# ---------------------------------------------------------------------------
# Background RAG task helper
# ---------------------------------------------------------------------------

_rag_bg_lock = threading.Lock()

def _trigger_bg_rag(
    full_results: list[CandidateResult],
    store: ResumeStore,
    state: RankingState,
    jd_text: str,
    jd_skills: set[str],
    jd_vector: np.ndarray,
    jd_modified_at: int,
    jd_fp: str,
) -> None:
    top_rag_results = full_results[:TOP_RAG]
    needs_rag = [r for r in top_rag_results if not r.rag_explanation]
    if not needs_rag:
        return

    def _worker():
        with _rag_bg_lock:
            try:
                res_with_rag = explain_top_candidates(
                    top_rag_results, store, jd_text, jd_skills,
                    jd_vector=jd_vector, top_n=TOP_RAG, rag_cache=None,
                )
                final_top = res_with_rag[:TOP_RAG]
                with state.rag_lock():
                    for r in final_top:
                        resume = store.get(r.candidate_id)
                        if resume:
                            state.set_cached_rag(
                                r.candidate_id, jd_fp,
                                resume.file_hash or "", r.rag_explanation or {}
                            )
                state.set_rag_window([r.candidate_id for r in final_top])
                # Publish the ENTIRE ranked list, preserving full UI state
                state.update_results(full_results, jd_text, jd_skills, jd_modified_at)
            except Exception as e:
                logger.error("Background RAG failed: %s", e)

    threading.Thread(target=_worker, daemon=True, name="bg-rag").start()


# ---------------------------------------------------------------------------
# Shared rerank + RAG helper
# ---------------------------------------------------------------------------

def _run_full_rerank(
    jd_cache: ActiveJDCache,
    store: ResumeStore,
    state: RankingState,
    weight_updater: WeightUpdater,
    *,
    reuse_cosine: bool = False,
    source: str = "event",
) -> None:
    """
    Full rerank + background RAG generation for the active JD cache.

    Steps:
    1. RRF retrieval (or reuse cached cosine window).
    2. Hybrid scoring.
    3. CE rerank.
    4. Publish results immediately (UI sees updated ranking fast).
    5. RAG explanation generation (reuses cached payloads where valid).
    6. Publish again with explanations filled in.

    This is the single shared implementation used by JD events, feedback events,
    and the incremental resume path fallback — no more code duplication.
    """
    jd_fp     = _jd_fingerprint(jd_cache.text)
    weights   = weight_updater.weights
    blend     = weight_updater.final_blend_weights

    # --- 1. Retrieval ---
    print(f"[DEBUG-RERANK] Starting rerank (source={source}). Store count={store.count()}")
    if reuse_cosine:
        cosine_heap = state.get_cosine_topk()          # min-heap (cos, cid)
        cosine_list = cosine_heap_to_list(cosine_heap) # sorted (cid, cos) for scoring
        print(f"[DEBUG-RERANK] Resuing cosine heap of size {len(cosine_heap)}")
    else:
        cosine_heap = []
        cosine_list = []
        print(f"[DEBUG-RERANK] Not reusing cosine heap. Recomputing RRF...")

    if not cosine_heap:
        cosine_list, ats_by_id, _ = compute_rrf_topk(
            jd_text=jd_cache.text,
            jd_vector=jd_cache.vector,
            jd_skills=jd_cache.skills,
            store=store,
            top_k=TOP_K,
        )
        # Guard: if RRF returned empty but store has candidates, fall back to pure dense.
        if not cosine_list and store.count() > 0:
            cosine_list = compute_cosine_topk(jd_cache.vector, store, top_k=TOP_K)
            ats_by_id   = store.windowed_bm25_scores(
                candidate_ids=[cid for cid, _ in cosine_list],
                query_text=jd_cache.text + "\n" + " ".join(sorted(jd_cache.skills or set())),
            )
        cosine_heap = cosine_list_to_heap(cosine_list)  # convert → heap for state
        state.set_cosine_topk(cosine_heap)
        print(f"[DEBUG-RERANK] New cosine list length: {len(cosine_list)}")
    else:
        print(f"[DEBUG] Reaching ats_by_id"); ats_by_id = store.windowed_bm25_scores(
            candidate_ids=[cid for cid, _ in cosine_list],
            query_text=jd_cache.text + "\n" + " ".join(sorted(jd_cache.skills or set())),
        )

    # --- 2. Hybrid scoring ---
    hybrid_topk = build_hybrid_topk(
        cosine_topk=cosine_list,   # build_hybrid_topk expects (cid, cos) retrieval format
        store=store,
        jd_skills=jd_cache.skills,
        min_exp=jd_cache.min_exp,
        weights=weights,
        jd_vector=jd_cache.vector,
        jd_skill_vector=jd_cache.skill_vector,
        ats_scores_by_id=ats_by_id,
    )
    state.set_hybrid_topk(hybrid_topk)

    # --- 3. CE rerank + result assembly ---
    print(f"[DEBUG-RERANK] Hybrid topk size: {len(hybrid_topk)}")
    print(f"[DEBUG] Reaching CE rerank"); results, ce_scores = run_query_from_hybrid_ranking(
        jd_text=jd_cache.text,
        hybrid_ranking=hybrid_topk,
        store=store,
        jd_skills=jd_cache.skills,
        return_ce_scores=True,
        final_blend_weights=blend,
    )
    print(f"[DEBUG-RERANK] Final results size after CE rerank: {len(results)}")
    ce_ids = [r.candidate_id for r in results[:TOP_RERANK]]
    state.set_cross_encoder_window(ce_ids, ce_scores)

    # --- 4. Inject any already-cached RAG payloads into results, publish fast ---
    for r in results[:TOP_RAG]:
        resume = store.get(r.candidate_id)
        if resume:
            cached = state.get_cached_rag(r.candidate_id, jd_fp, resume.file_hash or "")
            if cached:
                r.rag_explanation = cached

    # Publish the FULL ranking list (not truncated to TOP_RAG) so UI sees all candidates
    print(f"[DEBUG] Updating results"); state.update_results(results, jd_cache.text, jd_cache.skills, jd_cache.modified_at)

    # --- 5. RAG generation (background, fills in missing explanations) ---
    _trigger_bg_rag(
        results, store, state, jd_cache.text, jd_cache.skills,
        jd_cache.vector, jd_cache.modified_at, jd_fp
    )

    if _DEBUG_PIPELINE:
        print(f"[{source}] Rerank done. Top results: {[r.candidate_id for r in results[:TOP_RAG]]}")


# ---------------------------------------------------------------------------
# JD filesystem helpers
# ---------------------------------------------------------------------------

def _latest_jd_file(directory: str) -> Path | None:
    base = Path(directory)
    if not base.exists():
        return None
    files = [p for p in base.iterdir() if p.is_file()]
    if not files:
        return None
    return max(
        files,
        key=lambda p: (
            int(getattr(p.stat(), "st_ctime_ns", 0)),
            int(p.stat().st_mtime_ns),
            str(p.resolve()),
        ),
    )


def _read_jd_text(path: Path) -> str:
    try:
        return parse_file_bytes_to_text(path.read_bytes(), path.name)
    except Exception:
        return ""


def _configure_quiet_logs() -> None:
    for name in [
        "pathway_engine", "pathway", "unstructured", "pikepdf",
        "transformers", "sentence_transformers", "huggingface_hub",
        "beartype", "extraction.extractor", "__main__", "torch",
        "urllib3", "httpx",
    ]:
        logging.getLogger(name).setLevel(logging.ERROR)


# ---------------------------------------------------------------------------
# Pathway UDFs (must be defined at module level)
# ---------------------------------------------------------------------------

@pw.udf
def _parse_resume_udf(data: bytes, metadata: dict) -> str:
    return parse_file_bytes_to_text(data, metadata_path(metadata, "resume.txt"))


@pw.udf
def _parse_jd_udf(data: bytes, metadata: dict) -> str:
    return parse_file_bytes_to_text(data, metadata_path(metadata, "jd.txt"))


@pw.udf
def _metadata_path_udf(metadata: dict, fallback: str, data: bytes) -> str:
    from processing.document_processing import metadata_path
    import hashlib
    res = metadata_path(metadata, "")
    if not res:
        res = f"{fallback}_{hashlib.md5(data).hexdigest()[:8]}"
    return res


@pw.udf
def _metadata_modified_at_udf(metadata: dict) -> int:
    return metadata_modified_at(metadata)


@pw.udf
def _score_in_valid_range_udf(score: float) -> bool:
    try:
        s = float(score)
    except Exception:
        return False
    return 0.0 <= s <= 100.0


# ---------------------------------------------------------------------------
# Pipeline entry point
# ---------------------------------------------------------------------------

def build_and_run_pipeline(
    store: ResumeStore,
    weight_updater: WeightUpdater,
    state: RankingState,
) -> None:
    """
    Build Pathway graph branches and start runtime. Blocks until shutdown.
    Call from a daemon thread (as done in main.py).
    """
    _configure_quiet_logs()
    streams = create_streams()

    # ------------------------------------------------------------------
    # Candidate ID helper
    # ------------------------------------------------------------------

    def _candidate_id_from_path(path_str: str) -> str:
        """Stable MD5-based candidate ID from normalised absolute path."""
        raw = str(path_str or "").strip()
        if not raw:
            return ""
        p = Path(raw)
        if not p.is_absolute():
            p = Path(RESUME_DIR) / p.name
        try:
            resolved = str(p.resolve()) if p.exists() else str(p)
        except Exception:
            resolved = str(p)
        return hashlib.md5(resolved.encode()).hexdigest()[:16]

    # --- Removed manual python bootstrap as requested by user. ---
    # Files present on disk at startup will now be streamed natively through Pathway 
    # exactly the same as files added later!

    # ------------------------------------------------------------------
    # Stream 1: Resumes
    # ------------------------------------------------------------------

    resume_texts = streams.resumes.select(
        text=_parse_resume_udf(pw.this.data, pw.this._metadata),
        path=_metadata_path_udf(pw.this._metadata, "resume.pdf", pw.this.data),
        raw_bytes=pw.this.data,
    )

    @pw.udf
    def _enrich_and_store_udf(text: str, path: str, raw_bytes: bytes) -> str:
        """
        Resume branch callback.

        1. Derive stable candidate ID.
        2. Handle delete/retraction events (empty bytes = file removed).
        3. Enrich and upsert into store.
        4. INCREMENTAL RERANK: only trigger if the resume enters or displaces top-K.
        """
        cid = _candidate_id_from_path(path)
        if not cid:
            return ""
        try:
            raw_text = str(text or "").strip()
            normalised_path = Path(path) if path else None
            if normalised_path and not normalised_path.is_absolute():
                normalised_path = Path(RESUME_DIR) / normalised_path.name
                
            # --- Enrich and upsert ---
            print(f"[DEBUG-RESUME] Processing text of length {len(raw_text)} for {cid}...")
            enriched = enrich_resume(
                cid, text, raw_bytes,
                source_path=str(normalised_path) if normalised_path else path,
            )
            store.upsert(enriched)
            print(f"[DEBUG-RESUME] Upserted {cid} into store. Store count is now {store.count()}")

            # --- Incremental rerank gate ---
            jd_cache = state.get_active_jd_cache()
            if jd_cache is None:
                print(f"[DEBUG-RESUME] Aborting: jd_cache is None")
                return cid

            # Compute cosine similarity between new resume and active JD.
            print(f"[DEBUG-RESUME] Computing dot product for {cid}")
            new_cosine = float(np.dot(enriched.full_vector, jd_cache.vector))
            print(f"[DEBUG-RESUME] Computed cosine for {cid} -> {new_cosine}")

            # Retrieve current cached cosine min-heap.
            prev_cosine_heap = state.get_cosine_topk()
            print(f"[DEBUG-RESUME] prev_cosine_heap has length {len(prev_cosine_heap)}")

            # Remove Case A: User explicitly requested to skip bootstrap 
            # and ALWAYS use the incremental path since lists are now initialized to TOP_K placeholders.

            # Case B: resume is already in the window → it updated, always rerank.
            in_window = any(c == cid for _, c in prev_cosine_heap)   # O(K)
            print(f"[DEBUG-RESUME] In window check: {in_window}")

            # Case C: resume score beats the weakest in the window, or window is not full.
            # With min-heap, the weakest is always at index 0 → O(1)!
            worst_score = prev_cosine_heap[0][0]
            would_enter = (len(prev_cosine_heap) < TOP_K) or (new_cosine > worst_score)
            print(f"[DEBUG-RESUME] would_enter check: {would_enter} (worst_score: {worst_score}, top_K: {TOP_K})")

            if not in_window and not would_enter:
                # Resume is outside top-K and would not displace anyone.
                # No ranking change is possible — skip the expensive rerank.
                print(f"[DEBUG-RESUME] Skipping {cid} because not in window and not entering")
                return cid

            print(f"[DEBUG-RESUME] Proceeding with incremental path for {cid}...")
            # Incremental path: update cosine heap then rerank.
            updated_cosine_heap = insert_candidate_into_topk(
                prev_cosine_heap, cid, new_cosine, top_k=TOP_K
            )
            state.set_cosine_topk(updated_cosine_heap)

            print(f"[DEBUG] Reaching ats_by_id"); ats_by_id = store.windowed_bm25_scores(
                candidate_ids=[c for _, c in updated_cosine_heap if c], # filter out empty strings
                query_text=jd_cache.text + "\n" + " ".join(sorted(jd_cache.skills or set())),
            )
            prev_hybrid = state.get_hybrid_topk()
            print(f"[DEBUG] Reaching updated_hybrid"); updated_hybrid = update_hybrid_topk_incremental(
                previous_hybrid_topk=prev_hybrid,
                previous_cosine_topk=prev_cosine_heap,
                updated_cosine_topk=updated_cosine_heap,
                store=store,
                jd_skills=jd_cache.skills,
                min_exp=jd_cache.min_exp,
                weights=weight_updater.weights,
                jd_vector=jd_cache.vector,
                jd_skill_vector=jd_cache.skill_vector,
                updated_candidate_id=cid,
                ats_scores_by_id=ats_by_id,
            )
            state.set_hybrid_topk(updated_hybrid)

            # Assemble results + CE rerank using incremental hybrid ranking.
            print(f"[DEBUG] Reaching CE rerank"); results, ce_scores = run_query_from_hybrid_ranking(
                jd_text=jd_cache.text,
                hybrid_ranking=updated_hybrid,
                store=store,
                jd_skills=jd_cache.skills,
                return_ce_scores=True,
                final_blend_weights=weight_updater.final_blend_weights,
            )
            ce_ids = [r.candidate_id for r in results[:TOP_RERANK]]
            state.set_cross_encoder_window(ce_ids, ce_scores)
            print(f"[DEBUG] results:{results}")
            print(f"[DEBUG] ce_scores: {ce_scores}")

            jd_fp = state.get_current_jd_fingerprint()
            print("good")

            # Inject cached RAG payloads and publish quickly.
            for r in results[:TOP_RAG]:
                resume = store.get(r.candidate_id)
                if resume:
                    cached = state.get_cached_rag(r.candidate_id, jd_fp, resume.file_hash or "")
                    if cached:
                        r.rag_explanation = cached

            # Publish the FULL ranking list (not truncated to TOP_RAG) so UI sees all candidates
            print(f"[DEBUG] Updating results"); state.update_results(results, jd_cache.text, jd_cache.skills, jd_cache.modified_at)

            # Background RAG for candidates missing an explanation.
            _trigger_bg_rag(
                results, store, state, jd_cache.text, jd_cache.skills,
                jd_cache.vector, jd_cache.modified_at, jd_fp
            )
            print("Done with resume")

        except Exception as exc:
            logger.error("Resume event failed for %s: %s", path, exc)
        return cid

    _resume_sink = resume_texts.select(
        candidate_id=_enrich_and_store_udf(
            pw.this.text,
            pw.this.path,
            pw.this.raw_bytes,
        )
    )

    # ------------------------------------------------------------------
    # Stream 2: Job descriptions
    # ------------------------------------------------------------------

    jd_events = streams.job_descriptions.select(
        text=_parse_jd_udf(pw.this.data, pw.this._metadata),
        path=_metadata_path_udf(pw.this._metadata, "jd.txt", pw.this.data),
        modified_at=_metadata_modified_at_udf(pw.this._metadata),
    )

    # Serialise JD processing so concurrent Pathway callbacks don't race.
    _jd_event_lock = threading.Lock()

    @pw.udf
    def _rerank_on_jd_udf(jd_text: str, jd_modified_at: int, jd_path: str) -> str:
        with _jd_event_lock:
            return _handle_jd_event(jd_text, jd_modified_at, jd_path, source="pathway_event")

    def _handle_jd_event(
        jd_text: str,
        jd_modified_at: int,
        jd_path: str,
        *,
        force: bool = False,
        source: str = "event",
    ) -> str:
        """
        Process a JD file event.

        - Resolves the best on-disk JD text (Pathway delete events carry empty bytes).
        - De-duplicates based on (fingerprint, modified_at) unless force=True.
        - Enforces single-file rule, clears stale feedback on JD switch.
        """
        raw_text = str(jd_text or "").strip()

        # Resolve disk path.
        p = Path(str(jd_path or ""))
        if str(p) and not p.is_absolute():
            p = Path(JD_DIR) / p.name
        if not str(p) or not p.exists() or not p.is_file():
            latest = _latest_jd_file(JD_DIR)
            p = latest if latest is not None else p

        active_text = raw_text
        active_mod  = int(jd_modified_at or 0)

        # Delete/retraction events carry empty text — read from disk instead.
        if not active_text and str(p) and p.is_file():
            active_text = _read_jd_text(p)
            if active_mod <= 0:
                active_mod = int(p.stat().st_mtime_ns)

        if not active_text.strip():
            return "no-jd"

        incoming_fp  = _jd_fingerprint(active_text)
        previous_fp  = state.get_current_jd_fingerprint()
        current_mod  = state.get_current_jd_modified_at()

        if not force and incoming_fp == previous_fp and active_mod <= current_mod:
            return "noop"

        # Enforce single active JD file.
        keep_path = str(p.resolve()) if str(p) and p.is_file() else ""
        if not keep_path:
            latest = _latest_jd_file(JD_DIR)
            keep_path = str(latest.resolve()) if latest else ""
        if keep_path:
            keep_only_file(JD_DIR, keep_path)

        # Clear feedback files when JD content changes.
        if incoming_fp != previous_fp:
            clear_feedback_files()

        # Prepare JD artifacts and update active cache.
        jd_vec, jd_skills, jd_min_exp, jd_skill_vec = prepare_jd_for_ranking(active_text)
        cache = ActiveJDCache(
            text=active_text,
            vector=jd_vec,
            skill_vector=jd_skill_vec,
            skills=jd_skills,
            min_exp=jd_min_exp,
            modified_at=active_mod,
        )
        state.set_active_jd_cache(cache)

        # Wait briefly if store is empty (JD arrived before resume bootstrap).
        for _ in range(6):
            if store.count() > 0:
                break
            time.sleep(0.35)

        if store.count() > 0:
            _run_full_rerank(cache, store, state, weight_updater, source=source)

        return "ok"

    _jd_sink = jd_events.select(
        status=_rerank_on_jd_udf(pw.this.text, pw.this.modified_at, pw.this.path)
    )

    # ------------------------------------------------------------------
    # Optional JD fail-safe poller (guards against missed Pathway events)
    # ------------------------------------------------------------------

    if _JD_FAILSAFE_POLL:
        def _jd_poller() -> None:
            last_key = ""
            while True:
                try:
                    latest = _latest_jd_file(JD_DIR)
                    if latest is None:
                        time.sleep(1.5)
                        continue

                    latest = latest.resolve()
                    # Enforce single-file rule.
                    all_files = [f for f in Path(JD_DIR).iterdir() if f.is_file()]
                    if len(all_files) > 1:
                        keep_only_file(JD_DIR, str(latest))

                    stat    = latest.stat()
                    text    = _read_jd_text(latest)
                    fp      = _jd_fingerprint(text)
                    key     = f"{latest}:{int(stat.st_mtime_ns)}:{int(getattr(stat,'st_ctime_ns',0))}:{fp}"

                    if key != last_key:
                        last_key = key
                        # De-duplicate with Pathway JD stream via fingerprint check.
                        _handle_jd_event(
                            text, int(stat.st_mtime_ns), str(latest),
                            force=False, source="poll",
                        )
                except Exception as exc:
                    logger.error("JD poller error: %s", exc)
                time.sleep(1.5)

        threading.Thread(target=_jd_poller, daemon=True, name="jd-poller").start()

    # ------------------------------------------------------------------
    # Stream 3: Recruiter feedback
    # ------------------------------------------------------------------

    feedback_events = streams.feedback.select(
        candidate_id=pw.this.candidate_id,
        score=pw.this.score,
        path=_metadata_path_udf(pw.this._metadata, "feedback.csv"),
        modified_at=_metadata_modified_at_udf(pw.this._metadata),
    )
    valid_feedback = feedback_events.filter(_score_in_valid_range_udf(pw.this.score))

    @pw.udf
    def _update_weights_udf(candidate_id: str, score: float, modified_at: int) -> str:
        """
        Feedback branch callback.

        1. Resolve component scores for the candidate (from cache → on-demand compute).
        2. Apply EMA weight update.
        3. Full rerank with updated weights, reusing cached explanations where possible.
        """
        resume   = store.get(candidate_id)
        jd_cache = state.get_active_jd_cache()

        component_scores: dict[str, float] = {}

        if resume:
            # Priority 1: hybrid window cache (covers wider window than UI TOP_RAG).
            for h_score, cid, comps in state.get_hybrid_topk():
                if cid == candidate_id and isinstance(comps, dict):
                    ce_cache = state.get_cross_encoder_scores()
                    component_scores = {
                        "cosine":  float(comps.get("cosine",  0.0)) * 100.0,
                        "jaccard": float(comps.get("jaccard", 0.0)) * 100.0,
                        "exp":     float(comps.get("exp",     0.0)) * 100.0,
                        "ats":     float(comps.get("ats",     0.0)) * 100.0,
                        "hybrid":  float(h_score) * 100.0,
                        "ce":      float(ce_cache.get(cid, h_score)) * 100.0,
                    }
                    break

            # Priority 2: UI results snapshot.
            if not component_scores:
                for r in state.get_results():
                    if r.candidate_id == candidate_id:
                        component_scores = {
                            "cosine":  r.cosine_score,
                            "jaccard": r.jaccard_score,
                            "exp":     r.exp_score,
                            "ats":     r.ats_score,
                            "hybrid":  r.hybrid_score,
                            "ce":      r.cross_encoder_score,
                        }
                        break

            # Priority 3: on-demand compute (candidate outside current windows).
            if not component_scores and jd_cache is not None:
                scored = score_single_candidate(
                    jd_text=jd_cache.text,
                    candidate_id=candidate_id,
                    store=store,
                    weights=weight_updater.weights,
                    jd_vector=jd_cache.vector,
                    jd_skills=jd_cache.skills,
                    min_exp=jd_cache.min_exp,
                    jd_skill_vector=jd_cache.skill_vector,
                )
                if scored is not None:
                    component_scores = {
                        "cosine":  scored.cosine_score,
                        "jaccard": scored.jaccard_score,
                        "exp":     scored.exp_score,
                        "ats":     scored.ats_score,
                        "hybrid":  scored.hybrid_score,
                        "ce":      scored.cross_encoder_score,
                    }

        weight_updater.process_feedback(candidate_id, score, component_scores)

        if jd_cache is not None:
            _run_full_rerank(
                jd_cache, store, state, weight_updater,
                reuse_cosine=True, source="feedback_event",
            )
        return "ok"

    _feedback_sink = valid_feedback.select(
        status=_update_weights_udf(pw.this.candidate_id, pw.this.score, pw.this.modified_at)
    )

    # Register sinks so Pathway keeps all branches live.
    pw.io.null.write(_resume_sink,   name="resume-sink")
    pw.io.null.write(_jd_sink,       name="jd-sink")
    pw.io.null.write(_feedback_sink, name="feedback-sink")

    pw.run(monitoring_level=pw.MonitoringLevel.NONE)
