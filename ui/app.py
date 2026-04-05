"""
Streamlit recruiter-facing interface for live ranking and explanations.

UI responsibilities:
- Show ingestion/ranking readiness and key runtime counters.
- Render ranked candidate table with component score breakdown.
- Display per-candidate RAG explanations with graceful fallback badges.
- Auto-refresh to reflect Pathway-driven background updates.

Changes from original:
- _read_feedback_map no longer silently re-scales [0,1] range values.
  Scores are always stored in [0,100] by _upsert_feedback; the [0,1]
  accept path was masking bugs and causing inconsistent weight updates.
- Sidebar auto-refresh interval control added (1–10 s).
"""
from __future__ import annotations

import base64
import csv
import hashlib
import json
import time
from pathlib import Path

import pandas as pd
import streamlit as st

from pipeline.pathway_pipeline import RankingState
from processing.resumes.store import ResumeStore
from utils.config import FEEDBACK_DIR, JD_DIR, LLM_BACKEND, RESUME_DIR

st.set_page_config(
    page_title="Resume Screener — Real-Time AI",
    page_icon="🔍",
    layout="wide",
)


# ---------------------------------------------------------------------------
# Session state helpers
# ---------------------------------------------------------------------------

def _get_globals():
    store:   ResumeStore  = st.session_state.get("store")
    updater               = st.session_state.get("weight_updater")
    state:  RankingState  = st.session_state.get("ranking_state")
    return store, updater, state


# ---------------------------------------------------------------------------
# Formatting helpers
# ---------------------------------------------------------------------------

def _tier_badge(tier: int) -> str:
    colours = {1: "🟢", 2: "🟡", 3: "🔵"}
    labels  = {1: "T1 spaCy", 2: "T2 LLM", 3: "T3 Enriched"}
    return f"{colours.get(tier, '⚪')} {labels.get(tier, f'T{tier}')}"


def _score_bar(score: float) -> str:
    s      = max(0.0, min(100.0, float(score)))
    filled = int(round(s / 10.0))
    return "█" * filled + "░" * (10 - filled) + f"  {s:.1f}"


def _results_hash(results: list, jd_text: str) -> str:
    payload = [
        {
            "rank":         r.rank,
            "candidate_id": r.candidate_id,
            "final":        round(float(r.final_score), 4),
            "hybrid":       round(float(r.hybrid_score), 4),
            "rag":          bool(r.rag_explanation),
        }
        for r in results
    ]
    raw = json.dumps({"jd": jd_text[:256], "rows": payload}, sort_keys=True)
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


# ---------------------------------------------------------------------------
# Feedback persistence
# ---------------------------------------------------------------------------

def _feedback_csv_path() -> Path:
    d = Path(FEEDBACK_DIR).resolve()
    d.mkdir(parents=True, exist_ok=True)
    return d / "recruiter_feedback.csv"


def _read_feedback_map() -> dict[str, float]:
    """
    Read latest saved recruiter review per candidate.

    Scores are always stored in [0, 100] by _upsert_feedback.
    Values outside that range are silently dropped (malformed rows).
    """
    fp = _feedback_csv_path()
    if not fp.exists():
        return {}
    result: dict[str, float] = {}
    try:
        with fp.open("r", newline="", encoding="utf-8") as fh:
            for row in csv.DictReader(fh):
                cid = (row.get("candidate_id") or "").strip()
                raw = (row.get("score") or "").strip()
                if not cid or not raw:
                    continue
                try:
                    val = float(raw)
                    if 0.0 <= val <= 100.0:
                        result[cid] = val
                except Exception:
                    continue
    except Exception:
        pass
    return result


def _upsert_feedback(candidate_id: str, score: float) -> Path:
    """
    Persist feedback.

    1) Append to canonical `recruiter_feedback.csv` (UI history source of truth).
    2) Emit a one-row timestamped event file so Pathway detects the change
       even on filesystems where appending to an existing CSV is not triggered.

    Score is always written in [0, 100].
    """
    fp         = _feedback_csv_path()
    file_exists = fp.exists() and fp.stat().st_size > 0
    with fp.open("a", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        if not file_exists:
            w.writerow(["candidate_id", "score"])
        w.writerow([candidate_id, f"{float(score):.1f}"])

    event_name = f"feedback_event_{int(time.time() * 1000)}_{candidate_id[:6]}.csv"
    event_path = fp.parent / event_name
    with event_path.open("w", newline="", encoding="utf-8") as fh:
        w = csv.writer(fh)
        w.writerow(["candidate_id", "score"])
        w.writerow([candidate_id, f"{float(score):.1f}"])

    return fp


# ---------------------------------------------------------------------------
# RAG explanation panel
# ---------------------------------------------------------------------------

def _render_rag_panel(rag: dict, candidate_name: str) -> None:
    if not rag:
        st.caption("No explanation available.")
        return

    explanation = (rag.get("explanation") or "").strip()
    confidence  = float(rag.get("confidence_score", 0.0) or 0.0)
    reliability = str(rag.get("reliability_label",    "unknown") or "unknown")
    indicator   = str(rag.get("reliability_indicator","unknown") or "unknown")

    cmeta1, cmeta2, cmeta3 = st.columns(3)
    cmeta1.metric("Confidence",  f"{confidence:.1f}/100")
    cmeta2.metric("Reliability", reliability.upper())
    cmeta3.caption(f"Signal: `{indicator}`")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.markdown("**✅ Matched Keywords**")
        matched = rag.get("matched_skills", [])
        st.markdown(" ".join(f"`{sk}`" for sk in matched) if matched else "_None_")

    with col2:
        st.markdown("**❌ Missing Keywords**")
        missing = rag.get("missing_skills", [])
        st.markdown(" ".join(f"`{sk}`" for sk in missing) if missing else "_None_")

    with col3:
        st.markdown("**⭐ Bonus Keywords**")
        bonus = rag.get("bonus_skills", [])
        st.markdown(" ".join(f"`{sk}`" for sk in bonus) if bonus else "_None_")

    if explanation:
        st.markdown("**💬 Reasoning**")
        st.info(explanation)


# ---------------------------------------------------------------------------
# Feedback controls
# ---------------------------------------------------------------------------

def _render_feedback_controls(
    candidate_id: str,
    candidate_name: str,
    existing_score: float | None,
    updater=None,
    component_scores: dict | None = None,
) -> None:
    if existing_score is not None:
        st.caption(f"Current saved review: `{existing_score:.1f}/100`")
    with st.form(f"feedback_form_{candidate_id}", clear_on_submit=True):
        feedback_score = st.slider(
            "Recruiter Review Score",
            min_value=0.0,
            max_value=100.0,
            value=float(existing_score if existing_score is not None else 50.0),
            step=1.0,
            help="0 = reject, 100 = strong accept",
            key=f"feedback_score_{candidate_id}",
        )
        submitted = st.form_submit_button("Save Review")
        if submitted:
            applied_live = False
            if updater is not None:
                try:
                    updater.process_feedback(
                        candidate_id=candidate_id,
                        score=float(feedback_score),
                        component_scores=dict(component_scores or {}),
                    )
                    applied_live = True
                except Exception:
                    pass
            feedback_path = _upsert_feedback(candidate_id, feedback_score)
            if applied_live:
                st.success(
                    f"Saved review for {candidate_name} → {feedback_path.name} "
                    f"and applied live weight update (score={feedback_score:.1f})."
                )
            else:
                st.success(
                    f"Saved review for {candidate_name} → {feedback_path.name} "
                    f"(score={feedback_score:.1f})."
                )


# ---------------------------------------------------------------------------
# Document display helpers
# ---------------------------------------------------------------------------

def _render_resume_display(resume) -> None:
    if resume is None:
        return
    source = Path(resume.source_path).resolve() if resume.source_path else None
    if source and source.exists() and source.suffix.lower() == ".pdf":
        st.caption(f"Source file: `{source.name}`")
        pdf_bytes = source.read_bytes()
        st.download_button(
            "Download Resume PDF", data=pdf_bytes,
            file_name=source.name, mime="application/pdf",
            key=f"download_{resume.candidate_id}",
        )
        b64 = base64.b64encode(pdf_bytes).decode("utf-8")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="600" type="application/pdf"></iframe>',
            unsafe_allow_html=True,
        )
        return
    if resume.structured.raw_text:
        st.text(resume.structured.raw_text[:4000])


def _render_document_display(source_path: Path | None, raw_text: str, title: str) -> None:
    if source_path and source_path.exists() and source_path.suffix.lower() == ".pdf":
        st.caption(f"Source file: `{source_path.name}`")
        pdf_bytes = source_path.read_bytes()
        st.download_button(
            f"Download {title} PDF", data=pdf_bytes,
            file_name=source_path.name, mime="application/pdf",
            key=f"download_{title}_{source_path.name}",
        )
        b64 = base64.b64encode(pdf_bytes).decode("utf-8")
        st.markdown(
            f'<iframe src="data:application/pdf;base64,{b64}" '
            f'width="100%" height="600" type="application/pdf"></iframe>',
            unsafe_allow_html=True,
        )
        return
    st.text(raw_text[:4000])


# ---------------------------------------------------------------------------
# Weight summary
# ---------------------------------------------------------------------------

def _render_weight_summary(updater) -> None:
    if updater is None:
        return
    weights = updater.weights
    history = updater.get_history()

    st.subheader("⚖️ Current Weights")
    w1, w2, w3, w4 = st.columns(4)
    w1.metric("Cosine",     f"{weights.get('cosine',  0.0):.4f}")
    w2.metric("Jaccard",    f"{weights.get('jaccard', 0.0):.4f}")
    w3.metric("Experience", f"{weights.get('exp',     0.0):.4f}")
    w4.metric("ATS",        f"{weights.get('ats',     0.0):.4f}")

    blend = updater.final_blend_weights
    b1, b2 = st.columns(2)
    b1.metric("Final Blend: CE",     f"{blend.get('ce',     0.0):.4f}")
    b2.metric("Final Blend: Hybrid", f"{blend.get('hybrid', 0.0):.4f}")

    if history:
        last = history[-1]
        st.caption(
            f"Last feedback: score=`{last['score']:.1f}` | "
            f"prediction_before=`{last['prediction_before']:.1f}` | "
            f"error=`{last['error']:.1f}`"
        )


# ---------------------------------------------------------------------------
# Main render
# ---------------------------------------------------------------------------

def render() -> None:
    """Render full dashboard for the current shared ranking state snapshot."""
    store, updater, state = _get_globals()
    feedback_map          = _read_feedback_map()

    st.title("🔍 Real-Time AI Resume Screener")
    st.caption(
        f"Powered by Pathway · bge-small-en-v1.5 · stsb-roberta-base · "
        f"LLM backend: {LLM_BACKEND}"
    )

    # Top metrics
    col1, col2, col3 = st.columns(3)
    candidate_count  = store.count() if store else 0
    results          = state.get_results() if state else []
    current_jd_text  = state.current_jd if state else ""

    current_hash  = _results_hash(results, current_jd_text)
    previous_hash = st.session_state.get("last_results_hash", "")
    st.session_state["last_results_hash"] = current_hash

    col1.metric("Candidates indexed", candidate_count)
    col2.metric("Ranked candidates",  len(results))
    col3.metric("Current JD", "Loaded ✓" if (state and state.current_jd) else "Waiting…")

    if state and state.current_jd_modified_at:
        st.caption(f"Active JD updated_at(ns): `{state.current_jd_modified_at}`")

    st.divider()
    _render_weight_summary(updater)

    # Sidebar controls
    with st.sidebar:
        st.markdown("### Controls")
        if st.button("Reset Weights", disabled=(updater is None)):
            updater.reset()
            st.success("Weights reset to defaults.")
        refresh_interval = st.slider(
            "Auto-refresh interval (s)", min_value=1, max_value=10, value=3,
            key="refresh_interval",
        )

    st.divider()

    with st.expander("🧭 Ingestion Status", expanded=False):
        resumes_path  = Path(RESUME_DIR).resolve()
        jd_path       = Path(JD_DIR).resolve()
        feedback_path = Path(FEEDBACK_DIR).resolve()

        resumes_count  = sum(1 for p in resumes_path.glob("*") if p.is_file())
        jd_count       = sum(1 for p in jd_path.glob("*")      if p.is_file())
        feedback_count = sum(1 for p in feedback_path.glob("*") if p.is_file())

        st.caption(f"RESUME_DIR:   `{resumes_path}`")
        st.caption(f"JD_DIR:       `{jd_path}`")
        st.caption(f"FEEDBACK_DIR: `{feedback_path}`")

        c1, c2, c3 = st.columns(3)
        c1.metric("Resume files",   resumes_count)
        c2.metric("JD files",       jd_count)
        c3.metric("Feedback files", feedback_count)

        if jd_count == 0 or resumes_count == 0:
            st.info(
                "Pipeline waits until at least 1 JD file and 1 resume file "
                "are present in the monitored folders."
            )

    st.divider()

    # -----------------------------------------------------------------------
    # Ranking table
    # -----------------------------------------------------------------------
    st.subheader("🏆 Candidate Rankings")

    if not results:
        st.info(
            "Waiting for resumes and a job description… "
            "Drop PDFs into `data/resumes/` and a JD into "
            "`data/job_descriptions/` to begin."
        )
    else:
        table_data = [
            {
                "Rank":          r.rank,
                "Name":          r.name,
                "Final Score":   f"{r.final_score:.1f}",
                "Cross-Encoder": f"{r.cross_encoder_score:.1f}",
                "Semantic":      f"{r.cosine_score:.1f}",
                "Skill Match":   f"{r.jaccard_score:.1f}",
                "Experience":    f"{r.exp_score:.1f}",
                "ATS":           f"{r.ats_score:.1f}",
                "Hybrid":        f"{r.hybrid_score:.1f}",
            }
            for r in results
        ]
        st.dataframe(pd.DataFrame(table_data), hide_index=True)
        st.caption(
            "Use the review controls below each candidate to send "
            "recruiter feedback into the live CSV stream."
        )

        st.divider()

        # -------------------------------------------------------------------
        # Candidate detail + RAG panel
        # -------------------------------------------------------------------
        st.subheader("📋 Candidate Detail & Explanation")
        for r in results:
            with st.expander(
                f"#{r.rank} — {r.name}  |  Final: {r.final_score:.1f}",
                expanded=(r.rank == 1),
            ):
                detail_col, score_col = st.columns([2, 1])

                with detail_col:
                    st.markdown(f"### {r.name}")
                    st.markdown(
                        f"**Experience:** {r.experience_years} years  |  "
                        f"**Education:** {r.education or 'N/A'}  |  "
                        f"**Extraction:** {_tier_badge(r.extraction_tier)}"
                    )
                    with st.expander("🔑 Keywords", expanded=False):
                        if r.skills:
                            st.markdown(", ".join(r.skills[:40]))
                        else:
                            st.caption("No keywords available.")
                    if store:
                        resume = store.get(r.candidate_id)
                        if resume:
                            with st.expander("📄 Resume", expanded=False):
                                _render_resume_display(resume)

                with score_col:
                    st.markdown("**Score Breakdown**")
                    st.text(_score_bar(r.cosine_score)  + "  semantic")
                    st.text(_score_bar(r.jaccard_score) + "  skill match")
                    st.text(_score_bar(r.exp_score)     + "  experience")
                    st.text(_score_bar(r.ats_score)     + "  ATS / BM25")
                    st.markdown(f"**Hybrid:** `{r.hybrid_score:.1f}`")
                    st.markdown(f"**Cross-Encoder:** `{r.cross_encoder_score:.1f}`")
                    st.markdown(f"**Final:** `{r.final_score:.1f}`")
                    st.markdown("**Recruiter Review**")
                    _render_feedback_controls(
                        r.candidate_id,
                        r.name,
                        feedback_map.get(r.candidate_id),
                        updater=updater,
                        component_scores={
                            "cosine":  r.cosine_score,
                            "jaccard": r.jaccard_score,
                            "exp":     r.exp_score,
                            "ats":     r.ats_score,
                            "hybrid":  r.hybrid_score,
                            "ce":      r.cross_encoder_score,
                        },
                    )

                st.markdown("#### 🤖 RAG Explanation")
                _render_rag_panel(r.rag_explanation, r.name)

        st.divider()

    # -----------------------------------------------------------------------
    # Current JD preview
    # -----------------------------------------------------------------------
    if state and state.current_jd:
        jd_dir   = Path(JD_DIR).resolve()
        jd_files = sorted(p for p in jd_dir.glob("*") if p.is_file())
        jd_src   = jd_files[0] if len(jd_files) == 1 else None
        with st.expander("📄 Current Job Description", expanded=False):
            _render_document_display(jd_src, state.current_jd, "JD")

    # Auto-refresh
    time.sleep(refresh_interval)
    st.rerun()


if __name__ == "__main__":
    render()
