"""
Job-description enrichment helpers.

Transforms raw JD text into:
- structured extraction (skills, min experience, sections),
- dense embedding vector for semantic matching,
- compact tuple output used by ranking pipeline.
"""
from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from processing.resumes.enrichment import embed

if TYPE_CHECKING:
    from processing.jd.extractor import JDData


@dataclass
class EnrichedJD:
    """Single enriched JD artifact consumed by ranking and explainer layers."""
    raw_text: str
    structured: "JDData"
    vector: np.ndarray
    skill_vector: np.ndarray
    skills: set[str]
    min_experience_years: float


def _skill_focus_text(structured: "JDData", raw_text: str) -> str:
    """
    Build a JD text focused only on skills requirements for semantic skill matching.
    """
    chunks = structured.section_chunks or {}
    lines: list[str] = []
    for key in ("must_have", "preferred"):
        txt = str(chunks.get(key, "") or "").strip()
        if txt:
            lines.append(f"[{key}] {txt}")
    if structured.skills:
        lines.append("[skills] " + ", ".join(structured.skills))
    focused = "\n".join(lines).strip()
    return focused if focused else (raw_text or "")


def enrich_jd(jd_text: str) -> EnrichedJD:
    """Extract structured fields and embed the JD for matching/ranking."""
    # Local import avoids occasional module-load ordering issues during
    # Streamlit startup/reload cycles.
    from processing.jd.extractor import extract_jd
    structured = extract_jd(jd_text)
    vector = embed(structured.raw_text[:4096])
    skill_vector = embed(_skill_focus_text(structured, jd_text)[:2048])
    skills = set(structured.skills or [])
    min_exp = structured.min_experience_years
    return EnrichedJD(
        raw_text=jd_text,
        structured=structured,
        vector=vector,
        skill_vector=skill_vector,
        skills=skills,
        min_experience_years=min_exp,
    )


def prepare_jd(jd_text: str):
    """
    Compatibility helper used by rankers and orchestrator callbacks.

    Returns:
        tuple[np.ndarray, set[str], float]:
            (jd_vector, jd_skill_set, min_experience_years)
    """
    enriched = enrich_jd(jd_text)
    return enriched.vector, enriched.skills, enriched.min_experience_years


def prepare_jd_for_ranking(jd_text: str):
    """
    Extended helper for ranking paths needing section-based skill semantics.

    Returns:
        tuple[np.ndarray, set[str], float, np.ndarray]:
            (jd_vector, jd_skill_set, min_experience_years, jd_skill_vector)
    """
    enriched = enrich_jd(jd_text)
    return enriched.vector, enriched.skills, enriched.min_experience_years, enriched.skill_vector
