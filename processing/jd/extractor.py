"""
Three-tier job-description extraction pipeline.

Tier 1:
- Deterministic section parsing + regex heuristics.

Tier 2:
- Mandatory local-LLM structure + cleanup:
  - Parse the full JD into a draft structured payload.
  - Merge tier-1 deterministic sections with the draft.
  - Run a single strict "repair" pass on the merged view.

Tier 3:
- Local semantic enrichment for role/requirements:
  - infer implied skills
  - infer missing requirements (experience/education/responsibilities) when absent

Outputs `JDData`, plus helper wrappers for ranking compatibility.
"""
from __future__ import annotations

import json
import re

import spacy
from pydantic import BaseModel

from utils.llm_client import invoke_local_prompt
from utils.synonym_dict import infer_skills_from_weighted_texts, normalise_skill


def _trace(msg: str) -> None:
    return


_EXP_SINGLE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)", re.I)
_EXP_RANGE_RE = re.compile(r"(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)", re.I)
_EDU_RE = re.compile(
    r"\b(b\.?tech|b\.?e\.?|b\.?sc|m\.?tech|m\.?sc|m\.?s\.?|ph\.?d|mba|bachelor|master|doctorate)\b",
    re.I,
)

_SPLIT_RE = re.compile(r"[,/|;•·\t]+")
_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•]\s*")
_TOKEN_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9 .#+/&-]{1,45}$")
_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")
_DATEISH_RE = re.compile(r"\b\d{1,2}\s*(?:to|-|–)\s*\d{1,2}\b", re.I)
_NON_SKILL = {
    "requirements",
    "qualifications",
    "skills",
    "must have",
    "preferred",
    "responsibilities",
    "experience",
    "about us",
    "company",
    "role",
    "state",
}

_SECTION_PATTERNS = {
    "title": re.compile(r"\b(job title|position|role)\b", re.I),
    "summary": re.compile(r"\b(summary|about role|overview|about us)\b", re.I),
    "must_have": re.compile(r"\b(requirements?|must[- ]have|mandatory skills?)\b", re.I),
    "preferred": re.compile(r"\b(preferred|good to have|nice to have|bonus skills?)\b", re.I),
    "responsibilities": re.compile(r"\b(responsibilities|what you will do|duties)\b", re.I),
    "education": re.compile(r"\b(education|qualification|degree)\b", re.I),
}

try:
    _nlp = spacy.load("en_core_web_sm")
except OSError:
    _nlp = None



class JDData(BaseModel):
    """Structured JD representation consumed by ranking and explanation layers."""
    raw_text: str
    title: str = ""
    # Single keyword list used for overlap scoring and RAG.
    # In UI we treat these as "keywords" (not necessarily strict skills).
    skills: list[str] = []
    responsibilities: list[str] = []
    # Best-effort minimum education requirement (e.g., "BTECH", "BACHELOR").
    # This is informational for the demo; we do not hard-filter candidates by it.
    education: str = ""
    min_experience_years: float = 0.0
    section_chunks: dict[str, str] = {}
    extraction_tier: int = 1


def _norm_skill(text: str) -> str:
    """
    Light skill normalization for set operations:
    - lowercase
    - collapse whitespace
    - keep common token characters

    We intentionally avoid hard filtering against a fixed dictionary so the
    JD can surface emerging tool names during demos.
    """
    s = re.sub(r"[^a-zA-Z0-9#+./ -]+", " ", str(text or "")).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return normalise_skill(s) if s else ""


def _infer_mapped_skills_from_text(text: str, max_items: int = 30) -> list[str]:
    """Infer canonical skills from JD text."""
    return infer_skills_from_weighted_texts(
        weighted_texts=[(text or "", 1.0)],
        max_items=max_items,
        min_score=1.0,
    )


def _infer_mapped_skills_from_jd_context(
    jd_text: str,
    section_chunks: dict[str, str],
    max_items: int = 30,
) -> list[str]:
    """Infer canonical skills with weighted JD section awareness."""
    weighted = [
        (section_chunks.get("must_have", ""), 2.8),
        (section_chunks.get("preferred", ""), 2.0),
        (section_chunks.get("summary", ""), 1.2),
        (section_chunks.get("responsibilities", ""), 1.1),
        (jd_text or "", 1.0),
    ]
    return infer_skills_from_weighted_texts(weighted, max_items=max_items, min_score=1.2)


def _dedupe_skills(
    skills: list[str],
    max_items: int = 60,
    source_text: str = "",
    weighted_context: list[str] | None = None,
) -> list[str]:
    """
    Normalize + de-dupe skills while preserving useful non-dictionary keywords.

    Behavior:
    - If token maps via synonym dictionary, keep canonical form.
    - If token does not map, keep cleaned token (avoid over-pruning JD terms).
    - Also add dictionary-inferred skills from full JD text.
    """
    seen: set[str] = set()
    out: list[str] = []
    for s in skills or []:
        cleaned = _norm_skill(s)
        if not cleaned:
            continue
        if cleaned in seen:
            continue
        seen.add(cleaned)
        out.append(cleaned)
        if len(out) >= max_items:
            break
    inferred_list = _infer_mapped_skills_from_text(source_text, max_items=max_items)
    if weighted_context:
        joined = "\n".join([str(x or "") for x in weighted_context if str(x or "").strip()])
        inferred_list = _infer_mapped_skills_from_text(joined, max_items=max_items) + inferred_list

    for inferred in inferred_list:
        if inferred in seen:
            continue
        seen.add(inferred)
        out.append(inferred)
        if len(out) >= max_items:
            break
    return out


def _clean_token(token: str) -> str:
    """Normalize bullet-like text fragments into compact token candidates."""
    token = _BULLET_PREFIX_RE.sub("", token).strip().strip(":").strip("-").strip()
    token = re.sub(r"\s+", " ", token)
    return token


def _is_skill_like(token: str) -> bool:
    """Heuristic filter for candidate skill-like phrases in JD text."""
    if not token:
        return False
    lower = token.lower()
    if lower in _NON_SKILL:
        return False
    if lower.startswith("including "):
        return False
    if _YEAR_RE.search(lower) or _DATEISH_RE.search(lower):
        return False
    # Avoid numeric-only and date/time fragments.
    digit_ratio = sum(ch.isdigit() for ch in lower) / max(1, len(lower))
    if digit_ratio >= 0.20:
        return False
    if " to " in lower and any(ch.isdigit() for ch in lower):
        return False
    if len(lower) < 2:
        return False
    if len(lower.split()) > 4:
        return False
    return bool(_TOKEN_RE.match(token))


def _extract_title(jd_text: str) -> str:
    """Best-effort role title extraction using the first compact line."""
    lines = [ln.strip() for ln in jd_text.splitlines() if ln.strip()]
    if not lines:
        return ""
    first = lines[0]
    if len(first) <= 120:
        return first
    return ""


def _extract_sections(jd_text: str) -> dict[str, str]:
    """Bucket JD lines into semantic sections (must-have, preferred, etc.)."""
    _trace("_extract_sections called")
    lines = jd_text.splitlines()
    buckets: dict[str, list[str]] = {k: [] for k in _SECTION_PATTERNS}
    current = "summary"

    for ln in lines:
        stripped = ln.strip()
        if not stripped:
            continue
        switched = False
        for sec, pat in _SECTION_PATTERNS.items():
            if pat.search(stripped):
                current = sec
                switched = True
                break
        if not switched:
            buckets[current].append(stripped)

    chunks = {k: "\n".join(v).strip() for k, v in buckets.items()}
    if not chunks.get("summary"):
        chunks["summary"] = jd_text[:1200]
    return chunks


def _skills_from_text(text: str) -> list[str]:
    """Split section text into raw candidate skill tokens."""
    tokens: list[str] = []
    for ln in text.splitlines():
        for part in _SPLIT_RE.split(ln):
            cleaned = _clean_token(part)
            if _is_skill_like(cleaned):
                tokens.append(cleaned)
    return tokens


def _to_skill_tokens(raw_skills) -> list[str]:
    """Normalize arbitrary skill payload (str/list) into token list."""
    if raw_skills is None:
        return []
    if isinstance(raw_skills, str):
        raw_items = [raw_skills]
    elif isinstance(raw_skills, list):
        raw_items = [x for x in raw_skills if isinstance(x, str)]
    else:
        return []

    tokens: list[str] = []
    for item in raw_items:
        parts = re.split(r"[,/|;•·\t\n]+", item)
        for part in parts:
            cleaned = _clean_token(part)
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _keep_skill_like(raw_skills) -> list[str]:
    """Keep only skill-like tokens (noise filter), without dictionary filtering."""
    out: list[str] = []
    for token in _to_skill_tokens(raw_skills):
        if _is_skill_like(token):
            out.append(token)
    return out


def _extract_spacy_skills(jd_text: str) -> list[str]:
    """spaCy-backed fallback for skill-like entities and noun chunks."""
    _trace("_extract_spacy_skills called")
    if _nlp is None:
        return []
    doc = _nlp(jd_text[:8000])
    candidates: list[str] = []
    for ent in doc.ents:
        if ent.label_ in {"ORG", "PRODUCT", "WORK_OF_ART"}:
            token = _clean_token(ent.text)
            if _is_skill_like(token):
                candidates.append(token)
    for chunk in doc.noun_chunks:
        token = _clean_token(chunk.text)
        if _is_skill_like(token):
            candidates.append(token)
    return candidates


def _extract_min_experience(jd_text: str) -> float:
    """Parse minimum experience requirement from range/single-year patterns.

    Strategy:
    - Range patterns (e.g. "2-5 years") → take the lower bound; use the
      maximum of all such lower bounds when multiple ranges are present.
      This avoids _EXP_SINGLE_RE re-matching the upper end of a range and
      inflating the result beyond the actual minimum requirement.
    - Single mentions (e.g. "5+ years") → used only when no ranges found;
      take the minimum to stay conservative.
    """
    _trace("_extract_min_experience called")
    range_lowers: list[float] = []
    for lo, hi in _EXP_RANGE_RE.findall(jd_text):
        range_lowers.append(min(float(lo), float(hi)))
    if range_lowers:
        return max(range_lowers)  # e.g. "2-5 yrs AND 3-7 yrs" → min=3

    singles: list[float] = []
    for v in _EXP_SINGLE_RE.findall(jd_text):
        try:
            singles.append(float(v))
        except Exception:
            pass
    return min(singles) if singles else 0.0


def _extract_responsibilities(section_text: str) -> list[str]:
    """Extract concise responsibility bullets from responsibilities section."""
    items: list[str] = []
    for ln in section_text.splitlines():
        cleaned = _clean_token(ln)
        if not cleaned:
            continue
        if len(cleaned) < 5:
            continue
        items.append(cleaned)
    return list(dict.fromkeys(items))[:12]

def _norm_resp(text: str) -> str:
    """Normalize responsibility bullets for de-duplication."""
    s = str(text or "").strip().lower()
    s = re.sub(r"\s+", " ", s)
    s = re.sub(r"[^\w\s#+./-]+", "", s)
    return s


def _merge_responsibilities(
    primary: list[str],
    secondary: list[str],
    inferred: list[str],
    max_items: int = 16,
    min_items_before_infer: int = 6,
) -> list[str]:
    """
    Merge responsibility bullets with a clear precedence:
    - start with primary (usually tier2 full-parse)
    - add unique items from secondary (tier1/section-based)
    - only then add inferred items if the list is still sparse
    """
    out: list[str] = []
    seen: set[str] = set()

    def _add(items: list[str]) -> None:
        nonlocal out, seen
        for item in items or []:
            cleaned = str(item or "").strip()
            if not cleaned:
                continue
            key = _norm_resp(cleaned)
            if not key or key in seen:
                continue
            seen.add(key)
            out.append(cleaned)
            if len(out) >= max_items:
                return

    _add(primary)
    _add(secondary)
    if len(out) < min_items_before_infer:
        _add(inferred)
    return out[:max_items]


def _tier1_extract(jd_text: str) -> dict:
    """
    Run deterministic JD extraction.

    Tier 2 is mandatory in this project, so we keep tier 1 intentionally simple
    and do not compute/track a separate confidence score.
    """
    _trace("_tier1_extract called")
    sections = _extract_sections(jd_text)
    fields: dict = {
        "title": _extract_title(jd_text),
        "section_chunks": sections,
    }

    must_tokens = _skills_from_text(sections.get("must_have", "") or sections.get("summary", ""))
    pref_tokens = _skills_from_text(sections.get("preferred", ""))
    all_tokens = must_tokens + pref_tokens
    if len(all_tokens) < 6:
        all_tokens.extend(_extract_spacy_skills(jd_text))

    skills = _dedupe_skills(
        _keep_skill_like(all_tokens),
        max_items=30,
        source_text=jd_text,
        weighted_context=[sections.get("must_have", ""), sections.get("preferred", "")],
    )
    if len(skills) < 3:
        skills = _dedupe_skills(
            list(skills) + _keep_skill_like(all_tokens),
            max_items=30,
            source_text=jd_text,
            weighted_context=[sections.get("must_have", ""), sections.get("preferred", "")],
        )
    fields["skills"] = skills

    min_exp = _extract_min_experience(jd_text)
    fields["min_experience_years"] = min_exp

    edu_matches = _EDU_RE.findall(jd_text)
    fields["education"] = edu_matches[0].upper() if edu_matches else ""

    resp = _extract_responsibilities(sections.get("responsibilities", ""))
    fields["responsibilities"] = resp
    return fields

_TIER2_PARSE_FULL_JD_PROMPT = """You are a job-description parser.
Parse the full JD into structured sections and extracted keyword lists.

Return STRICT JSON with exactly these keys:
  title (string),
  section_chunks (object with keys: title, summary, must_have, preferred, responsibilities, education),
  skills (list of strings),
  responsibilities (list of strings),
  min_experience_years (number),
  education (string)

Guidelines:
- `skills` are JOB-RELEVANT KEYWORDS (not necessarily strict skills).
  - Good: "python", "sql", "rest api", "aws", "kubernetes", "time series", "rag", "react"
  - Bad: "2019 to 2026", "work history", "including garages", "City, State", long sentences
  - Keep 1-4 words per item. No dates/time ranges. No numbers-only tokens.
- `responsibilities` are concise action bullets (5-140 chars).
  - Good: "Build REST APIs for internal tools"
  - Bad: "Responsibilities:", "2016 to 09", paragraph-long text
- `education` is a short requirement string if present ("BTECH", "BACHELOR", "MASTER"), else empty string.
- If unknown, use empty list/string or 0.

JD text (truncated):
{jd_text}

Return JSON only."""

_TIER2_REPAIR_COMBINED_PROMPT = """You are a strict job-description validator and repair agent.
You are given:
1) the JD text
2) section chunks extracted from the JD
3) a draft structured extraction (skills/requirements)

Your job:
- remove nonsense (dates, locations, page headers, time ranges)
- ensure `skills` and `responsibilities` are clean and concise
- keep only information supported by the JD text (do not invent)

Return STRICT JSON with exactly these keys:
  title (string),
  section_chunks (object with keys: title, summary, must_have, preferred, responsibilities, education),
  skills (list of strings),
  responsibilities (list of strings),
  min_experience_years (number),
  education (string)

Rules:
- `skills` must be 1-4 words each and should look like a keyword/capability/tool/domain.
- Reject dates/time ranges (e.g., "2016 to 09", "2019-2022"), headings, and generic filler ("work history", "including ...").
- Reject location fragments ("City, State") and section labels ("requirements", "responsibilities").
- Keep only items that are clearly supported by the JD text.

Mini examples:
- Good skill: "rest api"
- Bad skill: "2017 to 09"
- Bad skill: "including wall protection"
- Responsibilities must be concise action bullets (5-140 chars), no dates/time ranges, no headings.
- If a field is unknown, return empty list/string or 0.

JD text (truncated):
{jd_text}

Section chunks:
{sections_json}

Draft extracted fields:
{current_json}

Return JSON only."""


def _parse_llm_json_object(raw: str) -> dict:
    if not raw:
        return {}
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        parsed = json.loads(raw)
        return parsed if isinstance(parsed, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            parsed = json.loads(match.group(0))
            return parsed if isinstance(parsed, dict) else {}
        except Exception:
            return {}
    return {}



def _tier2_parse_full_jd(jd_text: str) -> dict:
    """LLM pass to parse the full JD into sections + structured lists."""
    try:
        prompt = _TIER2_PARSE_FULL_JD_PROMPT.format(jd_text=jd_text[:3200])
        raw = invoke_local_prompt(prompt)
        return _parse_llm_json_object(raw)
    except Exception:
        return {}

def _tier2_repair_combined(jd_text: str, section_chunks: dict[str, str], current_fields: dict) -> dict:
    """LLM repair pass over merged sections + draft extraction."""
    try:
        prompt = _TIER2_REPAIR_COMBINED_PROMPT.format(
            jd_text=jd_text[:2400],
            sections_json=json.dumps(section_chunks or {}, indent=2)[:1800],
            current_json=json.dumps(current_fields or {}, indent=2)[:1800],
        )
        raw = invoke_local_prompt(prompt)
        parsed = _parse_llm_json_object(raw)
        out: dict = {}
        if isinstance(parsed.get("title"), str) and parsed.get("title").strip():
            out["title"] = parsed.get("title").strip()
        if isinstance(parsed.get("section_chunks"), dict):
            out["section_chunks"] = {
                k: str(v).strip()
                for k, v in parsed.get("section_chunks", {}).items()
                if str(v).strip()
            }
        for key in ["skills", "responsibilities"]:
            val = parsed.get(key)
            if isinstance(val, list):
                cleaned = [str(x).strip() for x in val if str(x).strip()]
                if key == "skills":
                    cleaned = [s for s in cleaned if _is_skill_like(s)]
                out[key] = cleaned
        num = parsed.get("min_experience_years")
        if isinstance(num, (int, float)):
            out["min_experience_years"] = float(num)
        edu = parsed.get("education")
        if isinstance(edu, str):
            out["education"] = edu.strip()
        return out
    except Exception:
        return {}


_TIER3_ENRICH_PROMPT = """You are a job-description enricher.
Given the JD and currently extracted fields, infer missing structure and implied requirements.

Return STRICT JSON with exactly these keys:
  inferred_skills (list of strings),
  inferred_responsibilities (list of strings),
  inferred_min_experience_years (number),
  inferred_education (string),
  ats_terms (list of short keyword strings)

Guidelines:
- This step is ADDITIVE: only add items that are strongly implied by the JD.
- `inferred_skills` should be short keywords (1-4 words). Do NOT add dates, locations, or generic filler.
  - Good: "docker", "kubernetes", "ci/cd", "rest api", "etl", "mlops"
  - Bad: "2017 to 09", "work history", "including garages"
- `ats_terms` should be a compact list of exact terms/phrases the ATS should look for (2-3 words max).
- If you cannot infer anything safely, return empty lists/strings and 0.

JD text (truncated):
{jd_text}

Current fields:
{current_json}

Return JSON only."""


def _tier3_enrich(jd_text: str, current_fields: dict) -> dict:
    """Infer implied skills/requirements (additive) from the full JD context."""
    try:
        prompt = _TIER3_ENRICH_PROMPT.format(
            jd_text=jd_text[:4000],
            current_json=json.dumps(current_fields or {}, indent=2)[:1800],
        )
        raw = invoke_local_prompt(prompt)
        parsed = _parse_llm_json_object(raw)
        out: dict = {}
        for key in [
            "inferred_skills",
            "inferred_responsibilities",
            "ats_terms",
        ]:
            val = parsed.get(key)
            if isinstance(val, list):
                out[key] = [str(x).strip() for x in val if str(x).strip()]
        num = parsed.get("inferred_min_experience_years")
        if isinstance(num, (int, float)):
            out["inferred_min_experience_years"] = float(num)
        edu = parsed.get("inferred_education")
        if isinstance(edu, str) and edu.strip():
            out["inferred_education"] = edu.strip()
        return out
    except Exception:
        return {}


def extract_jd(jd_text: str) -> JDData:
    """Orchestrate tiered JD extraction and return normalized `JDData`."""
    _trace(f"extract_jd start jd_chars={len(jd_text)}")
    tier1 = _tier1_extract(jd_text)
    tier = 1

    # Tier 2: parse first (full JD), merge with tier-1, then repair once.
    tier = 2
    parsed_full = _tier2_parse_full_jd(jd_text)

    tier1_sections = dict(tier1.get("section_chunks", {}) or {})
    merged_sections = dict(tier1_sections)
    full_sections = parsed_full.get("section_chunks") if isinstance(parsed_full.get("section_chunks"), dict) else {}
    if full_sections:
        merged_sections.update({k: str(v).strip() for k, v in full_sections.items() if str(v).strip()})

    title = str(parsed_full.get("title") or "").strip() if isinstance(parsed_full.get("title"), str) else ""
    if not title:
        title = str(tier1.get("title", "") or "")

    parsed_skills = parsed_full.get("skills") if isinstance(parsed_full.get("skills"), list) else []
    # Backward compatibility if the model returns old keys.
    if not parsed_skills:
        must_list = parsed_full.get("must_have_skills") if isinstance(parsed_full.get("must_have_skills"), list) else []
        pref_list = parsed_full.get("preferred_skills") if isinstance(parsed_full.get("preferred_skills"), list) else []
        parsed_skills = list(must_list) + list(pref_list)

    skills_from_sections = _skills_from_text(merged_sections.get("must_have", "") or merged_sections.get("summary", ""))
    skills_from_sections += _skills_from_text(merged_sections.get("preferred", ""))
    skills_candidates = _keep_skill_like(parsed_skills) + _keep_skill_like(skills_from_sections)
    inferred_context = _infer_mapped_skills_from_jd_context(jd_text, merged_sections, max_items=30)
    skills = _dedupe_skills(
        skills_candidates,
        max_items=30,
        source_text=(jd_text + "\n" + (merged_sections.get("must_have", "") or "") + "\n" + (merged_sections.get("preferred", "") or "")),
        weighted_context=[
            merged_sections.get("must_have", ""),
            merged_sections.get("preferred", ""),
            merged_sections.get("summary", ""),
            " ".join(inferred_context),
        ],
    )

    min_exp = parsed_full.get("min_experience_years")
    min_experience_years = float(min_exp) if isinstance(min_exp, (int, float)) and float(min_exp) >= 0.0 else float(tier1.get("min_experience_years", 0.0) or 0.0)

    education = str(parsed_full.get("education") or "").strip() if isinstance(parsed_full.get("education"), str) else ""
    if not education:
        education = str(tier1.get("education", "") or "")

    resp_full = parsed_full.get("responsibilities") if isinstance(parsed_full.get("responsibilities"), list) else []
    resp_full = [str(x).strip() for x in resp_full if str(x).strip()]
    resp_tier1 = tier1.get("responsibilities", []) if isinstance(tier1.get("responsibilities"), list) else []
    resp_tier1 = [str(x).strip() for x in resp_tier1 if str(x).strip()]
    resp_from_sections = _extract_responsibilities(merged_sections.get("responsibilities", ""))
    responsibilities = _merge_responsibilities(
        primary=resp_full or resp_from_sections,
        secondary=resp_tier1 or resp_from_sections,
        inferred=[],
        max_items=16,
    )

    draft = {
        "title": title,
        "section_chunks": merged_sections,
        "skills": skills,
        "responsibilities": responsibilities,
        "min_experience_years": min_experience_years,
        "education": education,
    }

    repaired = _tier2_repair_combined(jd_text, merged_sections, draft)
    if isinstance(repaired.get("title"), str) and repaired.get("title"):
        title = repaired["title"]
    if isinstance(repaired.get("section_chunks"), dict) and repaired.get("section_chunks"):
        merged_sections = dict(merged_sections)
        merged_sections.update(repaired["section_chunks"])
    if repaired.get("skills"):
        skills = _dedupe_skills(
            repaired["skills"],
            max_items=30,
            source_text=jd_text,
            weighted_context=[merged_sections.get("must_have", ""), merged_sections.get("preferred", "")],
        )
    if repaired.get("responsibilities"):
        responsibilities = _merge_responsibilities(
            primary=repaired["responsibilities"],
            secondary=responsibilities,
            inferred=[],
            max_items=16,
        )
    if isinstance(repaired.get("min_experience_years"), (int, float)) and float(repaired["min_experience_years"]) >= 0.0:
        min_experience_years = float(repaired["min_experience_years"])
    if isinstance(repaired.get("education"), str) and repaired.get("education"):
        education = repaired["education"]

    # Tier 3 (always): additive semantic enrichment.
    tier = 3
    enrich = _tier3_enrich(jd_text, {
        "title": title,
        "section_chunks": merged_sections,
        "skills": skills,
        "responsibilities": responsibilities,
        "min_experience_years": min_experience_years,
        "education": education,
    })
    skills = _dedupe_skills(
        skills + _keep_skill_like(enrich.get("inferred_skills", [])),
        max_items=30,
        source_text=jd_text,
        weighted_context=[merged_sections.get("must_have", ""), merged_sections.get("preferred", "")],
    )
    responsibilities = _merge_responsibilities(
        primary=responsibilities,
        secondary=[],
        inferred=(enrich.get("inferred_responsibilities", []) if isinstance(enrich.get("inferred_responsibilities"), list) else []),
        max_items=16,
    )
    if (not min_experience_years) and isinstance(enrich.get("inferred_min_experience_years"), (int, float)):
        min_experience_years = float(enrich["inferred_min_experience_years"])
    if (not education) and isinstance(enrich.get("inferred_education"), str) and enrich.get("inferred_education"):
        education = str(enrich["inferred_education"]).strip()

    if not merged_sections:
        merged_sections = _extract_sections(jd_text)

    _trace(
        f"extract_jd done tier={tier} skills={len(skills)} "
        f"min_exp={min_experience_years}"
    )
    return JDData(
        raw_text=jd_text,
        title=title,
        skills=list(skills),
        responsibilities=list(responsibilities or []),
        education=education,
        min_experience_years=float(min_experience_years or 0.0),
        section_chunks=dict(merged_sections or {}),
        extraction_tier=tier,
    )
