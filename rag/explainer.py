"""
RAG explanation engine for top-ranked candidates.

Core flow per candidate:
1. Retrieve most relevant resume sections using JD-vs-section cosine scores.
2. Prompt LLM with JD + structured candidate data + retrieved evidence chunks.
3. Parse strict JSON response, with robust fallback paths when parsing fails.

Reliability features:
- Prompt-echo and low-quality text detection.
- Local repair prompt for malformed model output.
- Deterministic fallback explanation when LLM output is unavailable.
- Cache keyed by JD fingerprint + candidate + file hash.
"""
from __future__ import annotations

import hashlib
import json
import logging
import os
import re

import numpy as np

from processing.jd.enrichment import prepare_jd
from processing.resumes.store import ResumeStore, EnrichedResume
from utils.config import LLM_BACKEND
from utils.llm_client import invoke_prompt
from utils.synonym_dict import expand_skill, normalise_skill

logger = logging.getLogger(__name__)
_RAG_CACHE_VERSION = "v2"
_DEBUG_RAG = str(os.getenv("DEBUG_RAG", "0")).lower() in {"1", "true", "yes"}
_GENERIC_SKILLS = {"communication", "leadership", "agile"}
_DOMAIN_KEYWORDS = {
    "software_ai": {
        "python", "sql", "typescript", "javascript", "react", "node", "api", "rest",
        "llm", "rag", "machine learning", "deep learning", "tensorflow", "pytorch",
        "model", "nlp", "data", "backend", "frontend", "cloud",
    },
    "manufacturing_ops": {
        "operator", "machine", "tooling", "production", "manufacturing", "forklift",
        "fabrication", "assembly", "inspection", "safety", "equipment", "maintenance",
        "warehouse", "material", "inventory", "process", "plant", "shop floor",
    },
    "finance_accounting": {
        "accounting", "accountant", "ledger", "journal", "reconciliation", "audit",
        "tax", "quickbooks", "finance", "financial", "invoice", "bookkeeping", "gaap",
    },
}
_DOMAIN_LABELS = {
    "software_ai": "software/AI",
    "manufacturing_ops": "manufacturing/ops",
    "finance_accounting": "finance/accounting",
}
_JD_SECTION_PATTERNS = {
    "title": re.compile(r"\b(job title|position|role)\b", re.I),
    "summary": re.compile(r"\b(summary|about role|overview|about us)\b", re.I),
    "must_have": re.compile(r"\b(requirements?|must[- ]have|mandatory skills?)\b", re.I),
    "preferred": re.compile(r"\b(preferred|good to have|nice to have|bonus skills?)\b", re.I),
    "responsibilities": re.compile(r"\b(responsibilities|what you will do|duties)\b", re.I),
    "education": re.compile(r"\b(education|qualification|degree)\b", re.I),
}


def _jd_fingerprint(jd_text: str) -> str:
    """Return stable SHA256 fingerprint used for JD-scoped cache keys."""
    return hashlib.sha256(jd_text.encode("utf-8")).hexdigest()


def _rag_log(message: str) -> None:
    return


def _print_rag_explanations(results: list, top_n: int) -> None:
    """No-op terminal logger for explanations."""
    return


def _parse_llm_json(raw: str) -> dict | None:
    """Parse strict-or-embedded JSON object from model output text."""
    if not raw:
        return None
    cleaned = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        obj = json.loads(cleaned)
        return obj if isinstance(obj, dict) else None
    except Exception:
        pass
    match = re.search(r"\{.*\}", cleaned, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else None
        except Exception:
            return None
    return None


def _looks_like_prompt_echo(text: str) -> bool:
    """Heuristic detector for accidental prompt echo instead of answer."""
    lowered = (text or "").lower()
    markers = [
        "matched_skills: skills in both the jd and resume",
        "missing_skills: skills required by jd but not in resume",
        "bonus_skills: valuable candidate skills not mentioned in jd",
        "return strict json",
        "return only the json object",
        "sentence 1: strongest match to the jd",
        "sentence 2: most important missing skill or risk",
        "sentence 3: extra strengths or differentiators",
        "sentence 4: cite direct resume evidence in [brackets]",
        "do not output json",
        "candidate skills:",
        "relevant resume sections:",
    ]
    return any(m in lowered for m in markers)


def _is_low_quality_text(text: str) -> bool:
    """Detect repetitive/empty low-information text for fallback routing."""
    t = (text or "").strip()
    if not t:
        return True
    words = t.split()
    if len(words) >= 50:
        unique_ratio = len(set(w.lower() for w in words)) / max(1, len(words))
        if unique_ratio < 0.15:
            return True
    segments = re.findall(r"[A-Za-z][^.!?\n]{8,80}", t)
    if segments:
        norm = [s.strip().lower() for s in segments]
        top_repeat = max(norm.count(x) for x in set(norm))
        if top_repeat >= 4:
            return True
    return False


def _has_sufficient_reasoning(text: str) -> bool:
    """Require more than a one-liner before accepting explanation text."""
    t = " ".join((text or "").split())
    if not t:
        return False
    if len(t) < 140:
        return False
    sentence_count = len(re.findall(r"[.!?]+", t))
    if sentence_count < 2:
        return False
    return True


def _clean_excerpt(text: str, limit: int = 160) -> str:
    """Normalize a short evidence excerpt for deterministic explanations."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= limit:
        return cleaned
    return cleaned[: limit - 3].rstrip(" ,;:.") + "..."


def _find_skill_evidence(skill: str, relevant_chunks: dict[str, str]) -> str:
    """Return the best local evidence snippet for a skill from retrieved chunks."""
    pattern = re.compile(rf"(.{{0,60}}\b{re.escape(skill)}\b.{{0,90}})", re.I | re.S)
    for text in relevant_chunks.values():
        match = pattern.search(text or "")
        if match:
            return _clean_excerpt(match.group(1).replace("\n", " "))
    return ""


def _top_evidence_snippets(
    matched: list[str],
    bonus: list[str],
    relevant_chunks: dict[str, str],
    limit: int = 2,
) -> list[str]:
    """Gather the strongest deterministic evidence snippets from retrieved chunks."""
    snippets: list[str] = []
    seen: set[str] = set()
    for skill in matched[:6] + bonus[:4]:
        excerpt = _find_skill_evidence(skill, relevant_chunks)
        if excerpt and excerpt.lower() not in seen:
            snippets.append(f"[{excerpt}]")
            seen.add(excerpt.lower())
        if len(snippets) >= limit:
            return snippets

    for text in relevant_chunks.values():
        excerpt = _clean_excerpt(text)
        if excerpt and excerpt.lower() not in seen:
            snippets.append(f"[{excerpt}]")
            seen.add(excerpt.lower())
        if len(snippets) >= limit:
            break
    return snippets


def _compute_explanation_confidence(
    matched: list[str],
    missing: list[str],
    relevant_chunks: dict[str, str],
    explanation_text: str,
    llm_failed: bool,
) -> tuple[float, str, str]:
    """
    Compute lightweight explanation confidence/reliability from already available signals.
    """
    total = max(1, len(matched) + len(missing))
    coverage = len(matched) / total

    evidence_hits = 0
    for skill in matched[:6]:
        if _find_skill_evidence(skill, relevant_chunks):
            evidence_hits += 1
    evidence_ratio = evidence_hits / max(1, min(len(matched), 6))

    text = str(explanation_text or "")
    sentence_count = len(re.findall(r"[.!?]+", text))
    citation_present = ("[" in text and "]" in text)
    structure_quality = 1.0 if (sentence_count >= 2 and citation_present) else 0.4

    raw_score = (0.50 * coverage) + (0.30 * evidence_ratio) + (0.20 * structure_quality)
    if llm_failed:
        raw_score -= 0.18
    score = max(0.0, min(100.0, raw_score * 100.0))

    if score >= 75.0:
        return score, "high", "grounded"
    if score >= 50.0:
        return score, "medium", "partially_grounded"
    return score, "low", "weak_or_fallback"


def _attach_confidence_fields(
    payload: dict,
    matched: list[str],
    missing: list[str],
    relevant_chunks: dict[str, str],
) -> dict:
    llm_failed = bool(payload.get("llm_failed", False))
    explanation_text = str(payload.get("explanation", "") or "")
    score, label, indicator = _compute_explanation_confidence(
        matched=matched,
        missing=missing,
        relevant_chunks=relevant_chunks,
        explanation_text=explanation_text,
        llm_failed=llm_failed,
    )
    out = dict(payload)
    out["confidence_score"] = round(score, 1)
    out["reliability_label"] = label
    out["reliability_indicator"] = indicator
    return out


def _fit_label(matched: list[str], missing: list[str], experience_years: float) -> str:
    """Assign a coarse recruiter-style fit label for fallback summaries."""
    total = len(matched) + len(missing)
    ratio = len(matched) / total if total else 0.5
    if ratio >= 0.75 and len(missing) <= 2 and experience_years >= 2:
        return "strong"
    if ratio >= 0.45 and len(missing) <= 5:
        return "moderate"
    return "limited"


def _experience_signal(experience_years: float) -> str:
    """Turn numeric years into a short narrative phrase."""
    if experience_years >= 8:
        return f"{experience_years:.0f}+ years of experience"
    if experience_years >= 3:
        return f"around {experience_years:.0f} years of experience"
    if experience_years > 0:
        return f"about {experience_years:.1f} years of experience"
    return "experience that is not clearly quantified in the resume"


def _count_domain_hits(text: str, keywords: set[str]) -> int:
    """Count keyword matches with phrase-aware substring heuristics."""
    lowered = f" {(text or '').lower()} "
    hits = 0
    for keyword in keywords:
        if f" {keyword} " in lowered or keyword in lowered:
            hits += 1
    return hits


def _extract_jd_sections_light(jd_text: str) -> dict[str, str]:
    """
    Lightweight JD section bucketing without invoking JD LLM extraction again.
    """
    lines = (jd_text or "").splitlines()
    buckets: dict[str, list[str]] = {k: [] for k in _JD_SECTION_PATTERNS}
    current = "summary"
    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        switched = False
        for sec, pat in _JD_SECTION_PATTERNS.items():
            if pat.search(stripped):
                current = sec
                switched = True
                break
        if not switched and current in buckets:
            buckets[current].append(stripped)
    out = {k: "\n".join(v).strip() for k, v in buckets.items()}
    if not out.get("summary"):
        out["summary"] = (jd_text or "")[:1200]
    return out


def _normalise_text(text: str) -> str:
    return " ".join((text or "").lower().split())


def _token_jaccard(a: str, b: str) -> float:
    ta = set(re.findall(r"[a-z0-9#+./-]+", _normalise_text(a)))
    tb = set(re.findall(r"[a-z0-9#+./-]+", _normalise_text(b)))
    if not ta or not tb:
        return 0.0
    return len(ta & tb) / len(ta | tb)


def _term_in_text(term: str, text: str) -> bool:
    escaped = re.escape(term.strip().lower())
    if not escaped:
        return False
    pattern = rf"(?<![a-z0-9]){escaped}(?![a-z0-9])"
    return re.search(pattern, text) is not None


def _skill_in_text(skill: str, text: str) -> bool:
    norm_text = _normalise_text(text)
    canonical = normalise_skill(skill)
    terms = {canonical}
    try:
        terms.update(expand_skill(canonical))
    except Exception:
        pass
    for term in terms:
        if _term_in_text(term, norm_text):
            return True
    return False


def _dominant_domain(text: str) -> tuple[str | None, int]:
    """Return the strongest matching coarse domain for a text blob."""
    scores = {
        domain: _count_domain_hits(text, keywords)
        for domain, keywords in _DOMAIN_KEYWORDS.items()
    }
    domain, score = max(scores.items(), key=lambda item: item[1])
    if score < 2:
        return None, 0
    return domain, score


def _non_generic_overlap_count(matched: list[str]) -> int:
    """Count matched skills after removing broad low-signal overlaps."""
    return sum(1 for skill in matched if skill.lower() not in _GENERIC_SKILLS)


def _fit_assessment(
    jd_text: str,
    resume: EnrichedResume,
    matched: list[str],
    missing: list[str],
) -> tuple[str, str | None]:
    """Assign fallback fit label with conservative guards for domain mismatch."""
    fit = _fit_label(matched, missing, resume.structured.experience_years)
    jd_domain, jd_hits = _dominant_domain(jd_text)
    resume_domain, resume_hits = _dominant_domain(
        " ".join(
            [
                resume.structured.raw_text,
                " ".join(resume.structured.skills),
                resume.structured.education or "",
            ]
        )
    )

    if jd_domain and resume_domain and jd_domain != resume_domain and jd_hits >= 2 and resume_hits >= 2:
        return "limited", (
            f"The resume appears more aligned with {_DOMAIN_LABELS.get(resume_domain, resume_domain)} work, "
            f"while the job description is centered on {_DOMAIN_LABELS.get(jd_domain, jd_domain)} requirements."
        )

    if _non_generic_overlap_count(matched) == 0 and (missing or jd_hits >= 2):
        return "limited", (
            "The apparent overlap is mostly generic rather than role-specific, so the candidate "
            "should be treated as a weak match without stronger JD-aligned evidence."
        )

    return fit, None


def _domain_backstop_missing(
    jd_text: str,
    resume: EnrichedResume,
    matched: list[str],
    missing: list[str],
) -> list[str]:
    """Inject domain-specific missing skills when JD extraction is too sparse."""
    jd_domain, jd_hits = _dominant_domain(jd_text)
    if not jd_domain or jd_hits < 2:
        return missing

    resume_text = " ".join(
        [
            resume.structured.raw_text.lower(),
            " ".join(resume.structured.skills).lower(),
            (resume.structured.education or "").lower(),
        ]
    )
    matched_lower = {skill.lower() for skill in matched}
    missing_lower = {skill.lower() for skill in missing}

    inferred: list[str] = []
    for keyword in sorted(_DOMAIN_KEYWORDS[jd_domain]):
        key = keyword.lower()
        if key in matched_lower or key in missing_lower:
            continue
        if key in resume_text:
            continue
        if key in jd_text.lower():
            inferred.append(keyword)
        if len(inferred) >= 4:
            break

    if missing:
        return missing + [skill for skill in inferred if skill.lower() not in missing_lower]
    return inferred


def _display_matched_skills(jd_text: str, matched: list[str]) -> list[str]:
    """Prefer JD-domain-relevant matched skills for fallback narration."""
    jd_domain, jd_hits = _dominant_domain(jd_text)
    if not jd_domain or jd_hits < 2:
        return matched

    domain_keywords = _DOMAIN_KEYWORDS[jd_domain]
    filtered = [
        skill for skill in matched
        if skill.lower() in domain_keywords or any(token in skill.lower() for token in domain_keywords)
    ]
    return filtered


def _deterministic_explanation(
    jd_text: str,
    resume: EnrichedResume,
    matched: list[str],
    missing: list[str],
    bonus: list[str],
    relevant_chunks: dict[str, str],
) -> str:
    """Build grounded recruiter-style fallback reasoning when LLM output is weak."""
    fit, caution = _fit_assessment(jd_text, resume, matched, missing)
    displayed_matched = _display_matched_skills(jd_text, matched)
    exp_text = _experience_signal(resume.structured.experience_years)
    matched_text = ", ".join(displayed_matched[:5]) if displayed_matched else "no clearly aligned skills"
    missing_text = ", ".join(missing[:4]) if missing else "no major missing skills in the extracted JD list"
    bonus_text = ", ".join(bonus[:4]) if bonus else ""
    education_text = (resume.structured.education or "").strip()
    evidence = _top_evidence_snippets(displayed_matched, bonus, relevant_chunks, limit=2)
    evidence_text = " ".join(evidence) if evidence else "[No direct excerpt available]"

    opening = (
        f"This candidate appears to be a {fit} fit for the role based on extracted resume evidence, "
        f"with {exp_text} and alignment on {matched_text}."
    )
    risk = (
        f"The main gaps against the job description are {missing_text}."
        if missing
        else "The extracted comparison does not show any major missing skills from the JD."
    )
    strengths = (
        f"Additional positive signals include {bonus_text}."
        if bonus_text
        else "The profile's strength comes primarily from the matched core skills already present in the JD."
    )
    education = (
        f"Education signal noted in the resume: {education_text}."
        if education_text
        else "The resume does not present a strong structured education signal."
    )
    caution_text = f"{caution} " if caution else ""
    return f"{opening} {caution_text}{risk} {strengths} {education} Evidence: {evidence_text}"


_REPAIR_PROMPT = """Convert this analysis into STRICT JSON with exactly these keys:
{{
  "matched_skills": ["..."],
  "missing_skills": ["..."],
  "bonus_skills": ["..."],
  "explanation": "..."
}}

Input text:
{raw_text}

Output only JSON."""

_PLAIN_EXPLAIN_PROMPT = """Write exactly 4 sentences evaluating candidate fit for the JD.
Sentence 1: strongest match to the JD.
Sentence 2: most important missing skill or risk.
Sentence 3: extra strengths or differentiators.
Sentence 4: cite direct resume evidence in [brackets].
Do not output JSON.

JOB DESCRIPTION:
{jd_text}

CANDIDATE SKILLS:
{skills}

RELEVANT RESUME SECTIONS:
{chunks}
"""

_LOCAL_STRUCTURED_EXPLAIN_PROMPT = """Write exactly 4 short sentences for a recruiter.
Use the structured facts below and do not output JSON.

Sentence 1: overall fit using the matched skills.
Sentence 2: main gaps using the missing skills.
Sentence 3: extra strengths using the bonus skills.
Sentence 4: cite direct resume evidence in [brackets].

JOB DESCRIPTION:
{jd_text}

MATCHED SKILLS:
{matched}

MISSING SKILLS:
{missing}

BONUS SKILLS:
{bonus}

RELEVANT RESUME SECTIONS:
{chunks}
"""


def _repair_llm_output(raw: str) -> dict | None:
    """Attempt to convert free-form model output into strict expected JSON schema."""
    repair_backend = (LLM_BACKEND or "none").lower()
    repaired_raw = invoke_prompt(
        _REPAIR_PROMPT.format(raw_text=raw[:2000]),
        backend=repair_backend,
    )
    return _parse_llm_json(repaired_raw)
# ---------------------------------------------------------------------------
# Section chunk retrieval — true RAG (not full-resume stuffing)
# ---------------------------------------------------------------------------

def _retrieve_relevant_chunks(
    resume: EnrichedResume,
    jd_vector: np.ndarray,
    top_n: int = 2,
) -> dict[str, str]:
    """Return top-N semantically relevant section chunks for grounded prompting."""
    if not resume.section_vectors:
        return {"full": resume.structured.raw_text[:1500]}

    scored_sections = []
    for section_name, sec_vec in resume.section_vectors.items():
        cosine = float(np.dot(jd_vector, sec_vec))
        chunk_text = resume.structured.section_chunks.get(section_name, "")
        if chunk_text.strip():
            scored_sections.append((cosine, section_name, chunk_text))

    scored_sections.sort(key=lambda x: x[0], reverse=True)
    return {name: text for _, name, text in scored_sections[:top_n]}


def _extract_freeform_explanation(raw: str, matched: list[str], missing: list[str], bonus: list[str]) -> dict | None:
    """Accept strong free-form text when JSON parsing fails."""
    if not raw or _looks_like_prompt_echo(raw) or _is_low_quality_text(raw):
        return None
    if not _has_sufficient_reasoning(raw):
        return None
    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "bonus_skills": bonus,
        "explanation": raw.strip()[:1200],
        "llm_failed": False,
    }


def _plain_explanation_response(
    active_backend: str,
    jd_text: str,
    skills: list[str],
    chunks_text: str,
    matched: list[str],
    missing: list[str],
    bonus: list[str],
) -> dict | None:
    """Try a simpler non-JSON prompt once before deterministic fallback."""
    plain_prompt = _PLAIN_EXPLAIN_PROMPT.format(
        jd_text=jd_text[:800],
        skills=", ".join(skills[:20]),
        chunks=chunks_text[:1500],
    )
    plain_raw = invoke_prompt(plain_prompt, backend=active_backend)
    if active_backend == "local":
        if not plain_raw or not plain_raw.strip():
            return None
        text = plain_raw.strip()
        # Local small models can produce repetitive/echo-like text; reject low-quality output.
        if _looks_like_prompt_echo(text) or _is_low_quality_text(text) or not _has_sufficient_reasoning(text):
            return None
        return {
            "matched_skills": matched,
            "missing_skills": missing,
            "bonus_skills": bonus,
            "explanation": text[:1200],
            "llm_failed": False,
        }
    return _extract_freeform_explanation(plain_raw, matched, missing, bonus)


def _local_structured_explanation_response(
    jd_text: str,
    chunks_text: str,
    matched: list[str],
    missing: list[str],
    bonus: list[str],
) -> dict | None:
    """Use a simpler non-JSON prompt for small local models."""
    prompt = _LOCAL_STRUCTURED_EXPLAIN_PROMPT.format(
        jd_text=jd_text[:800],
        matched=", ".join(matched[:8]) or "none",
        missing=", ".join(missing[:8]) or "none",
        bonus=", ".join(bonus[:5]) or "none",
        chunks=chunks_text[:1500],
    )
    raw = invoke_prompt(prompt, backend="local")
    if not raw:
        return None
    text = raw.strip()
    if not text:
        return None
    # Guard against repetitive/invalid local output; caller will fallback deterministically.
    if _looks_like_prompt_echo(text) or _is_low_quality_text(text) or not _has_sufficient_reasoning(text):
        return None
    return {
        "matched_skills": matched,
        "missing_skills": missing,
        "bonus_skills": bonus,
        "explanation": text[:1200],
        "llm_failed": False,
    }


# ---------------------------------------------------------------------------
# LLM prompt
# ---------------------------------------------------------------------------

_EXPLAIN_PROMPT = """You are an expert technical recruiter and talent analyst. You must provide a nuanced, highly insightful assessment of this candidate based ONLY on the provided evidence.

JOB DESCRIPTION:
{jd_text}

CANDIDATE STRUCTURED DATA:
Name: {name}
Experience: {exp} years
Education: {education}
Skills (normalised): {skills}

RANKING SIGNALS (context only, not evidence):
- Hybrid score: {hybrid_score}/100
- Cross-encoder score: {cross_encoder_score}/100
- Final rank score: {final_score}/100

RESUME SECTIONS (all extracted):
{resume_sections}

JD SECTIONS (light parsed):
{jd_sections}

RELEVANT RESUME SECTIONS (retrieved via semantic search):
{chunks}

Return STRICT JSON with exactly these 4 keys. No other text, no markdown.
{{
  "matched_skills": ["skill1", "skill2"],
  "missing_skills": ["skill3", "skill4"],
  "bonus_skills": ["skill5"],
  "explanation": "Write a deeply analytical, 4-6 sentence professional assessment. Cite EXACT resume phrases using [brackets] to prove your points."
}}

Rules for the explanation:
- Do not use generic filler words ("solid match", "strong candidate"). Provide specific analytical insights into WHY their background fits the JD.
- Address the complexity of their experience, the scale of their past roles, and specific tools/frameworks.
- Identify the most critical JD requirement they lack (if any) and assess the risk level of that gap.
- Highlight any advanced/bonus skills they bring that uniquely differentiate them.
- Cite specific evidence in [brackets] for every major claim (e.g., [Developed scalable microservices in Python] or [Managed a $5M P&L]).
- NEVER hallucinate capabilities, tools, or experiences not explicitly written in the resume text.
- If they are a poor fit, be ruthlessly objective about why. 
- Output ONLY valid JSON.
"""



# ---------------------------------------------------------------------------
# Main explainer
# ---------------------------------------------------------------------------

def explain_candidate(
    resume: EnrichedResume,
    jd_text: str,
    jd_vector: np.ndarray,
    jd_skills: set[str],
    ranking_context: dict | None = None,
) -> dict:
    """
    Build one candidate explanation payload with resilient parsing/fallback.

    Returns keys:
    - matched_skills
    - missing_skills
    - bonus_skills
    - explanation
    - llm_failed
    """
    # Retrieve most relevant section chunks (true RAG)
    relevant_chunks = _retrieve_relevant_chunks(resume, jd_vector, top_n=2)
    chunks_text = "\n\n".join(
        f"[{section.upper()}]\n{text[:600]}"
        for section, text in relevant_chunks.items()
    )
    resume_sections = resume.structured.section_chunks or {}
    resume_sections_text = "\n\n".join(
        f"[{k.upper()}]\n{(v or '')[:700]}"
        for k, v in resume_sections.items()
        if (v or "").strip()
    )[:3200]
    jd_sections = _extract_jd_sections_light(jd_text)
    jd_sections_text = "\n\n".join(
        f"[{k.upper()}]\n{(v or '')[:700]}"
        for k, v in jd_sections.items()
        if (v or "").strip()
    )[:3200]

    candidate_skills = set(resume.structured.skills)
    resume_text_norm = _normalise_text(resume.structured.raw_text or "")
    jd_text_norm = _normalise_text(jd_text or "")
    skills_text = ", ".join(resume.structured.skills[:20])
    matched: list[str] = []
    for skill in sorted(jd_skills):
        # Robust evidence check: skill is considered matched if extracted OR directly found in resume text.
        if skill in candidate_skills or _skill_in_text(skill, resume_text_norm):
            matched.append(skill)

    matched_set = set(matched)
    missing = sorted(jd_skills - matched_set)
    # When JD and resume are near-identical texts, avoid synthetic backstop "missing" inflation.
    same_source_like = _token_jaccard(jd_text_norm, resume_text_norm) >= 0.60
    if not same_source_like:
        missing = _domain_backstop_missing(jd_text, resume, matched, missing)
    bonus   = sorted(candidate_skills - jd_skills)[:5]  # cap bonus list

    try:
        prompt = _EXPLAIN_PROMPT.format(
            jd_text=jd_text[:800],
            name=resume.structured.name or resume.candidate_id,
            exp=resume.structured.experience_years,
            education=resume.structured.education,
            skills=skills_text,
            hybrid_score=float((ranking_context or {}).get("hybrid_score", 0.0)),
            cross_encoder_score=float((ranking_context or {}).get("cross_encoder_score", 0.0)),
            final_score=float((ranking_context or {}).get("final_score", 0.0)),
            ats_score=float((ranking_context or {}).get("ats_score", 0.0)),
            semantic_score=float((ranking_context or {}).get("semantic_score", 0.0)),
            resume_text=(resume.structured.raw_text or "")[:1600],
            resume_sections=resume_sections_text,
            jd_sections=jd_sections_text,
            chunks=chunks_text,
        )

        active_backend = (LLM_BACKEND or "none").lower()

        if active_backend == "local":
            local_response = _local_structured_explanation_response(
                jd_text,
                chunks_text,
                matched,
                missing,
                bonus,
            )
            if local_response is not None:
                _rag_log(f"[rag] {resume.candidate_id}: using local structured explanation")
                return _attach_confidence_fields(local_response, matched, missing, relevant_chunks)
            plain_response = _plain_explanation_response(
                active_backend,
                jd_text,
                resume.structured.skills,
                chunks_text,
                matched,
                missing,
                bonus,
            )
            if plain_response is not None:
                _rag_log(f"[rag] {resume.candidate_id}: using local plain explanation fallback")
                return _attach_confidence_fields(plain_response, matched, missing, relevant_chunks)
            _rag_log(f"[rag] {resume.candidate_id}: using deterministic fallback (local explanation failed)")
            return _attach_confidence_fields({
                "matched_skills": matched,
                "missing_skills": missing,
                "bonus_skills": bonus,
                "explanation": _deterministic_explanation(jd_text, resume, matched, missing, bonus, relevant_chunks),
                "llm_failed": True,
            }, matched, missing, relevant_chunks)

        raw = invoke_prompt(prompt, backend=active_backend)
        if not raw and active_backend == "auto":
            _rag_log("[rag] primary LLM returned empty -> trying local fallback")
            raw = invoke_prompt(prompt, backend="local")
        if not raw:
            _rag_log(f"[rag] {resume.candidate_id}: using deterministic fallback (empty LLM response)")
            return _attach_confidence_fields({
                "matched_skills": matched,
                "missing_skills": missing,
                "bonus_skills": bonus,
                "explanation": _deterministic_explanation(jd_text, resume, matched, missing, bonus, relevant_chunks),
                "llm_failed": True,
            }, matched, missing, relevant_chunks)
        parsed = _parse_llm_json(raw)
        if parsed is None:
            parsed = _repair_llm_output(raw)

        freeform_response = _extract_freeform_explanation(raw, matched, missing, bonus)
        if parsed is None and freeform_response is not None:
            _rag_log(f"[rag] {resume.candidate_id}: using LLM freeform explanation")
            return _attach_confidence_fields(freeform_response, matched, missing, relevant_chunks)

        if parsed is None and raw and not _looks_like_prompt_echo(raw) and not _is_low_quality_text(raw):
            _rag_log(f"[rag] {resume.candidate_id}: using LLM raw explanation")
            return _attach_confidence_fields({
                "matched_skills": matched,
                "missing_skills": missing,
                "bonus_skills": bonus,
                "explanation": raw.strip()[:1200],
                "llm_failed": False,
            }, matched, missing, relevant_chunks)

        if parsed is None and active_backend == "local":
            plain_response = _plain_explanation_response(
                active_backend,
                jd_text,
                resume.structured.skills,
                chunks_text,
                matched,
                missing,
                bonus,
            )
            if plain_response is not None:
                _rag_log(f"[rag] {resume.candidate_id}: using plain explanation fallback")
                return _attach_confidence_fields(plain_response, matched, missing, relevant_chunks)

        if parsed is None:
            _rag_log(f"[rag] {resume.candidate_id}: using deterministic fallback (parse/quality failure)")
            return _attach_confidence_fields({
                "matched_skills": matched,
                "missing_skills": missing,
                "bonus_skills": bonus,
                "explanation": _deterministic_explanation(jd_text, resume, matched, missing, bonus, relevant_chunks),
                "llm_failed": True,
            }, matched, missing, relevant_chunks)

        # Ensure all expected keys exist
        explanation_text = parsed.get("explanation", "No explanation generated.")
        if not _has_sufficient_reasoning(explanation_text):
            _rag_log(f"[rag] {resume.candidate_id}: using deterministic fallback (weak parsed explanation)")
            explanation_text = _deterministic_explanation(jd_text, resume, matched, missing, bonus, relevant_chunks)
        else:
            _rag_log(f"[rag] {resume.candidate_id}: using LLM JSON explanation")
        return _attach_confidence_fields({
            "matched_skills": parsed.get("matched_skills", matched),
            "missing_skills": parsed.get("missing_skills", missing),
            "bonus_skills":   parsed.get("bonus_skills", bonus),
            "explanation":    explanation_text,
            "llm_failed":     explanation_text != parsed.get("explanation", "No explanation generated."),
        }, matched, missing, relevant_chunks)

    except Exception as e:
        logger.error(f"RAG explanation failed for {resume.candidate_id}: {e}")
        _rag_log(f"[rag] {resume.candidate_id}: using deterministic fallback (exception)")
        return _attach_confidence_fields({
            "matched_skills": matched,
            "missing_skills": missing,
            "bonus_skills":   bonus,
            "explanation":    _deterministic_explanation(jd_text, resume, matched, missing, bonus, relevant_chunks),
            "llm_failed":     True,
        }, matched, missing, relevant_chunks)


def explain_top_candidates(
    results: list,  # list[CandidateResult]
    store: ResumeStore,
    jd_text: str,
    jd_skills: set[str],
    jd_vector: np.ndarray | None = None,
    top_n: int = 5,
    rag_cache: dict[tuple[str, str, str], dict] | None = None,
    changed_candidate_id: str | None = None,
) -> list:
    """
    Populate `rag_explanation` for top-N results, using optional cache reuse.
    """
    if jd_vector is None:
        # Keep vector/skills consistent when caller does not provide jd_vector.
        jd_vector, jd_skills, _min_exp = prepare_jd(jd_text)

    jd_fp = _jd_fingerprint(jd_text)
    if rag_cache is not None:
        # Cache key format: (version, jd_fp, candidate_id, file_hash)
        stale_jd_keys = [k for k in rag_cache if len(k) >= 2 and k[1] != jd_fp]
        for key in stale_jd_keys:
            rag_cache.pop(key, None)
        if changed_candidate_id:
            stale_candidate_keys = [
                k for k in rag_cache
                if len(k) >= 3 and k[1] == jd_fp and k[2] == changed_candidate_id
            ]
            for key in stale_candidate_keys:
                rag_cache.pop(key, None)

    for result in results[:top_n]:
        if isinstance(getattr(result, "rag_explanation", None), dict) and result.rag_explanation:
            continue
        resume = store.get(result.candidate_id)
        if resume is None:
            matched = list(getattr(result, "matched_jd_skills", []) or [])
            missing = list(getattr(result, "missing_jd_skills", []) or [])
            result.rag_explanation = {
                "matched_skills": matched,
                "missing_skills": missing,
                "bonus_skills": [],
                "explanation": (
                    "Explanation fallback: resume record unavailable in cache for this candidate at render time. "
                    "Ranking scores remain valid; resume evidence could not be retrieved for grounded narration."
                ),
                "llm_failed": True,
                "confidence_score": 15.0,
                "reliability_label": "low",
                "reliability_indicator": "no_resume_evidence",
            }
            continue
        cache_key = (_RAG_CACHE_VERSION, jd_fp, result.candidate_id, resume.file_hash or "")
        use_cache = rag_cache is not None and changed_candidate_id != result.candidate_id
        if use_cache and cache_key in rag_cache:
            _rag_log(f"[rag] cache hit for {result.candidate_id} ({result.name})")
            result.rag_explanation = rag_cache[cache_key]
            continue

        _rag_log(f"[rag] cache miss for {result.candidate_id} ({result.name}) -> calling LLM")
        explanation = explain_candidate(
            resume,
            jd_text,
            jd_vector,
            jd_skills,
            ranking_context={
                "hybrid_score": getattr(result, "hybrid_score", 0.0),
                "cross_encoder_score": getattr(result, "cross_encoder_score", 0.0),
                "final_score": getattr(result, "final_score", 0.0),
                "ats_score": getattr(result, "ats_score", 0.0),
                "semantic_score": getattr(result, "cosine_score", 0.0),
            },
        )
        result.rag_explanation = explanation
        if rag_cache is not None:
            rag_cache[cache_key] = explanation

    _print_rag_explanations(results, top_n=top_n)
    return results
