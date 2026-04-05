"""
Three-tier resume parsing and normalization pipeline.

Tier 1 (deterministic):
- Regex + section heuristics + spaCy entities/noun chunks.
- Fast and stable for standard resume formats.

Tier 2 (one-shot local LLM):
- Extract structured fields AND infer a small set of implicit keywords in one call.
- If parsing fails, fall back to tier-1 deterministic fields.
- Optional: run a repair prompt only when the first output is not valid JSON.

Primary output is `ResumeData`, used by ranking and RAG modules.
"""
from __future__ import annotations

import re
import json
import logging

import spacy
from pydantic import BaseModel

from utils.llm_client import invoke_local_prompt
from utils.synonym_dict import infer_skills_from_weighted_texts, normalise_skill

logger = logging.getLogger(__name__)

def _trace(msg: str) -> None:
    return


def _parse_llm_json_object(raw: str) -> dict:
    """Parse a JSON object from model output, tolerating wrapper text."""
    if not raw:
        return {}
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        obj = json.loads(raw)
        return obj if isinstance(obj, dict) else {}
    except Exception:
        pass
    match = re.search(r"\{.*\}", raw, flags=re.DOTALL)
    if match:
        try:
            obj = json.loads(match.group(0))
            return obj if isinstance(obj, dict) else {}
        except Exception:
            return {}
    return {}


def _parse_llm_json_list(raw: str) -> list:
    """Parse a JSON list from model output, tolerating wrapper text."""
    if not raw:
        return []
    raw = re.sub(r"^```(?:json)?|```$", "", raw, flags=re.MULTILINE).strip()
    try:
        arr = json.loads(raw)
        return arr if isinstance(arr, list) else []
    except Exception:
        pass
    match = re.search(r"\[.*\]", raw, flags=re.DOTALL)
    if match:
        try:
            arr = json.loads(match.group(0))
            return arr if isinstance(arr, list) else []
        except Exception:
            return []
    return []

try:
    _nlp = spacy.load("en_core_web_sm")
except OSError:
    _nlp = None

class ResumeData(BaseModel):
    """Structured candidate profile extracted from raw resume text."""
    candidate_id: str
    raw_text: str
    name: str = ""
    email: str = ""
    phone: str = ""
    # Free-form keywords used for overlap scoring and RAG prompts.
    # UI refers to these as "keywords" (not necessarily strict skills).
    skills: list[str] = []
    experience_years: float = 0.0
    education: str = ""
    qualifications: list[str] = []
    section_chunks: dict[str, str] = {}   # {"skills": ..., "experience": ..., ...}
    extraction_tier: int = 1              # 1, 2, or 3

_EMAIL_RE = re.compile(r"[a-zA-Z0-9_.+-]+@[a-zA-Z0-9-]+\.[a-zA-Z0-9-.]+")
_PHONE_RE = re.compile(r"(\+?\d[\d\s\-().]{7,15}\d)")
_EXP_RE = re.compile(r"(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)[\s\w]*experience", re.I)
_EXP_ANY_YEARS_RE = re.compile(r"\b(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)\b", re.I)
_EXP_RANGE_RE = re.compile(
    r"\b(\d+(?:\.\d+)?)\s*[-–]\s*(\d+(?:\.\d+)?)\s*(?:years?|yrs?)\b",
    re.I,
)
_EXP_TOTAL_RE = re.compile(
    r"(?:total|overall)\s+experience[^0-9]{0,20}(\d+(?:\.\d+)?)\s*\+?\s*(?:years?|yrs?)",
    re.I,
)
_DATE_SPAN_RE = re.compile(
    r"\b(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?"
    r"((?:19|20)\d{2})\s*[-–]\s*"
    r"(?:(?:(?:jan|feb|mar|apr|may|jun|jul|aug|sep|sept|oct|nov|dec)[a-z]*\s+)?"
    r"((?:19|20)\d{2})|present|current|now)\b",
    re.I,
)
_EDU_RE   = re.compile(
    r"\b(b\.?tech|b\.?e\.?|b\.?sc|m\.?tech|m\.?sc|m\.?s\.?|ph\.?d|mba|bachelor|master|doctorate)\b",
    re.I,
)
_SKILL_SPLIT_RE = re.compile(r"[,/|;•·\t]+")
_BULLET_PREFIX_RE = re.compile(r"^\s*[-*•]\s*")
_SKILL_WORD_RE = re.compile(r"^[a-zA-Z0-9][a-zA-Z0-9 .#+/&-]{1,40}$")
_NON_SKILL_PHRASES = {
    "curriculum vitae",
    "resume",
    "professional summary",
    "work experience",
    "education",
    "projects",
    "skills",
    "technical skills",
    "responsibilities",
    "achievements",
    "references",
    "work history",
    "personal information",
    "united states",
    "southwestern illinois college",
    "aviation pilot program",
    "private pilot certificate",
    "high school diploma",
}

_BANNED_SKILL_SUBSTRINGS = {
    "college",
    "university",
    "school",
    "program",
    "certificate",
    "diploma",
    "work history",
    "personal information",
    "city",
    "state",
}

_YEAR_RE = re.compile(r"\b(19|20)\d{2}\b")


def _extract_experience_years(text: str) -> float:
    """
    Estimate total years of experience from common textual patterns.

    Signals considered:
    - Explicit statements ("5 years experience").
    - Ranges ("3-5 years" -> upper bound).
    - "Total/overall experience" phrases.
    - Year spans (e.g., "2019 - Present").
    """
    candidates: list[float] = []

    # Pattern: "3+ years experience"
    candidates.extend(float(v) for v in _EXP_RE.findall(text))

    # Pattern: "3-5 years" -> take upper bound as likely requirement/experience ceiling
    for lo, hi in _EXP_RANGE_RE.findall(text):
        try:
            candidates.append(max(float(lo), float(hi)))
        except Exception:
            pass

    # Pattern: "Total experience: 4 years"
    candidates.extend(float(v) for v in _EXP_TOTAL_RE.findall(text))

    # Generic "X years" (keep conservative values <= 60 to avoid phone/id noise)
    for v in _EXP_ANY_YEARS_RE.findall(text):
        try:
            x = float(v)
            if 0.0 < x <= 60.0:
                candidates.append(x)
        except Exception:
            pass

    # Date-span inference: "2019 - Present", "Jan 2018 - Mar 2021"
    for start_year, end_year in _DATE_SPAN_RE.findall(text):
        try:
            sy = int(start_year)
            ey = 2026 if not end_year else int(end_year)  # bounded fallback for "present"
            delta = max(0, ey - sy)
            if 0 <= delta <= 60:
                candidates.append(float(delta))
        except Exception:
            pass

    if not candidates:
        return 0.0

    # Prefer strongest explicit signal.
    exp_years = max(candidates)
    _trace(f"_extract_experience_years candidates={len(candidates)} max={exp_years}")
    return exp_years


def _clean_skill_token(token: str) -> str:
    """Trim bullets/separators and normalize spacing for skill tokens."""
    token = _BULLET_PREFIX_RE.sub("", token).strip().strip(":").strip("-").strip()
    token = re.sub(r"\s+", " ", token)
    return token


def _is_skill_like(token: str) -> bool:
    """Heuristic filter to suppress section labels/noise from skill candidates."""
    if not token:
        return False
    lower = token.lower()
    if lower in _NON_SKILL_PHRASES:
        return False
    if _YEAR_RE.search(lower):
        return False
    if any(bad in lower for bad in _BANNED_SKILL_SUBSTRINGS):
        return False
    if len(lower) < 2:
        return False
    if len(lower.split()) > 4:
        return False
    return bool(_SKILL_WORD_RE.match(token))


def _extract_known_skills_from_text(text: str) -> list[str]:
    """
    Best-effort deterministic skills from raw text without a fixed dictionary.

    Tier 2 + tier 3 are responsible for producing the primary skill list, so
    this method intentionally stays conservative.
    """
    return []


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
            cleaned = _clean_skill_token(part)
            if cleaned:
                tokens.append(cleaned)
    return tokens


def _norm_skill(text: str) -> str:
    """
    Light normalization for skill set operations.

    We intentionally avoid hard-filtering against a fixed dictionary so the
    extractor can surface new tools during demos.
    """
    s = re.sub(r"[^a-zA-Z0-9#+./ -]+", " ", str(text or "")).strip().lower()
    s = re.sub(r"\s+", " ", s)
    return normalise_skill(s) if s else ""


def _infer_mapped_skills_from_text(text: str, max_items: int = 30) -> list[str]:
    """Infer canonical skills from plain resume text."""
    return infer_skills_from_weighted_texts(
        weighted_texts=[(text or "", 1.0)],
        max_items=max_items,
        min_score=1.0,
    )


def _infer_mapped_skills_from_resume_context(
    raw_text: str,
    section_chunks: dict[str, str],
    max_items: int = 30,
) -> list[str]:
    """Infer canonical skills with weighted section awareness."""
    weighted = [
        (section_chunks.get("skills", ""), 2.5),
        (section_chunks.get("projects", ""), 1.6),
        (section_chunks.get("experience", ""), 1.3),
        (section_chunks.get("education", ""), 0.7),
        (raw_text or "", 1.0),
    ]
    return infer_skills_from_weighted_texts(weighted, max_items=max_items, min_score=1.2)


def _dedupe_skills(
    raw_skills,
    max_items: int = 80,
    source_text: str = "",
    weighted_context: list[str] | None = None,
) -> list[str]:
    """
    Normalize + de-dupe skills while preserving useful non-dictionary keywords.

    Behavior:
    - If token maps via synonym dictionary, keep canonical form.
    - If token does not map, keep cleaned token (to avoid over-strict pruning).
    - Also add dictionary-inferred skills from full text.
    """
    out: list[str] = []
    seen: set[str] = set()
    for token in _to_skill_tokens(raw_skills):
        if not _is_skill_like(token):
            continue
        canonical = _norm_skill(token)
        if not canonical:
            continue
        if canonical in seen:
            continue
        seen.add(canonical)
        out.append(canonical)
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


def _extract_skills_from_skills_section(text: str) -> list[str]:
    """
    Extract likely skills from explicit "skills" section boundaries.
    """
    _trace("_extract_skills_from_skills_section called")
    lines = [ln.strip() for ln in text.splitlines()]
    in_skills = False
    collected: list[str] = []

    header_re = re.compile(r"\b(skills?|technical skills?|competencies|tooling|technologies)\b", re.I)
    next_header_re = re.compile(
        r"\b(experience|education|projects?|summary|profile|certifications?)\b", re.I
    )

    for ln in lines:
        if not ln:
            continue
        if header_re.search(ln):
            in_skills = True
            continue
        if in_skills and next_header_re.search(ln):
            break
        if in_skills:
            for part in _SKILL_SPLIT_RE.split(ln):
                cleaned = _clean_skill_token(part)
                if _is_skill_like(cleaned):
                    collected.append(cleaned)

    return collected


def _extract_skills_spacy(text: str) -> list[str]:
    """
    Fallback skill harvesting using spaCy entities/chunks and synonym probes.
    """
    _trace("_extract_skills_spacy called")
    if _nlp is None:
        return []

    doc = _nlp(text[:8000])
    candidates: list[str] = []

    for ent in doc.ents:
        if ent.label_ in {"ORG", "PRODUCT", "WORK_OF_ART"}:
            token = _clean_skill_token(ent.text)
            if _is_skill_like(token):
                candidates.append(token)

    for chunk in doc.noun_chunks:
        token = _clean_skill_token(chunk.text)
        if _is_skill_like(token):
            candidates.append(token)

    return candidates


def _tier1_extract(text: str) -> dict:
    """
    Run deterministic extraction pass.

    Tier 2 is mandatory in this project, so tier 1 only provides a fast
    baseline that the local model will refine.
    """
    _trace("_tier1_extract called")
    fields: dict = {}

    # Email
    m = _EMAIL_RE.search(text)
    fields["email"] = m.group() if m else ""

    # Phone
    m = _PHONE_RE.search(text)
    fields["phone"] = m.group().strip() if m else ""

    # Experience years
    exp_years = _extract_experience_years(text)
    fields["experience_years"] = exp_years

    # Education
    edu_matches = _EDU_RE.findall(text)
    fields["education"] = edu_matches[0].upper() if edu_matches else ""

    # Section chunks must be extracted first so skills deduplication can use
    # the skills section as weighted context (previously this was always "").
    fields["section_chunks"] = _extract_sections(text)

    # Skills — ATS-style section extraction + spaCy fallback candidates
    found_skills = _extract_skills_from_skills_section(text)
    if len(found_skills) < 5:
        found_skills.extend(_extract_skills_spacy(text))
    found_skills = list(dict.fromkeys(s for s in found_skills if _is_skill_like(s)))
    fields["skills"] = _dedupe_skills(
        found_skills,
        source_text=text,
        weighted_context=[fields["section_chunks"].get("skills", "")],
    )

    fields["name"] = ""
    if _nlp:
        doc = _nlp(text[:500])  # only first 500 chars for speed
        for ent in doc.ents:
            if ent.label_ == "PERSON":
                fields["name"] = ent.text
                break

    return fields

# Tier 2 (one-shot) prompts (local model)

_ONE_SHOT_PROMPT = """You are a resume parser.
Extract structured fields AND infer a small set of implicit keywords in one pass.

Return STRICT JSON with exactly these keys:
  name (string),
  email (string),
  phone (string),
  experience_years (number),
  education (string),
  qualifications (list of strings),
  keywords (list of strings),
  inferred_keywords (list of strings),
  section_chunks (object with keys: skills, experience, education, projects)

Definitions:
- `keywords`: terms explicitly present in the resume that summarize tools, domains, and capabilities.
- `inferred_keywords`: up to 5 additional terms that are strongly implied by the resume even if not explicitly listed.

Rules:
- Each keyword should be 1-4 words.
- Do NOT output dates/time ranges, locations-only fragments, or headings ("work history", "professional summary").
- `section_chunks` must be copied from the resume text (no invention). Remove obvious repeated headers.
- If unknown, use empty list/string or 0.

Mini examples:
- Good keyword: "rest api"
- Bad keyword: "2017 to 09"
- Bad keyword: "including garages"

Example output (format only):
{{
  "name": "Jane Doe",
  "email": "jane@example.com",
  "phone": "+1 555 0100",
  "experience_years": 4,
  "education": "BACHELOR",
  "qualifications": ["AWS Certified Cloud Practitioner"],
  "keywords": ["python", "sql", "rest api", "aws"],
  "inferred_keywords": ["etl", "docker"],
  "section_chunks": {{"skills": "...", "experience": "...", "education": "...", "projects": "..."}}
}}

Resume text (truncated):
{resume_text}

Return JSON only."""

_ONE_SHOT_REPAIR_PROMPT = """You are a strict JSON repair tool.
Convert the text below into STRICT JSON for the schema described.

Schema keys (must match exactly):
  name, email, phone, experience_years, education, qualifications, keywords, inferred_keywords, section_chunks

If a value is unknown, use empty list/string or 0.
Return JSON only.

TEXT:
{raw_text}
"""


def _invoke_one_shot(text: str) -> tuple[dict, bool]:
    """
    Run the one-shot extraction prompt.

    Returns:
        (parsed_dict, attempted_llm)
    """
    prompt = _ONE_SHOT_PROMPT.format(resume_text=text[:3200])
    raw = invoke_local_prompt(prompt)
    if not raw:
        return {}, False
    parsed = _parse_llm_json_object(raw)
    if parsed:
        return parsed, True
    repaired_raw = invoke_local_prompt(_ONE_SHOT_REPAIR_PROMPT.format(raw_text=raw[:2200]))
    parsed2 = _parse_llm_json_object(repaired_raw)
    return (parsed2 if parsed2 else {}), True

# Section chunking for section-level retrieval

_SECTION_HEADERS = {
    "skills":      re.compile(r"\b(skills?|technical skills?|competencies)\b", re.I),
    "experience":  re.compile(r"\b(experience|work experience|employment|professional background)\b", re.I),
    "education":   re.compile(r"\b(education|academic|qualifications?|degrees?)\b", re.I),
    "projects":    re.compile(r"\b(projects?|personal projects?|key projects?)\b", re.I),
}


def _extract_sections(text: str) -> dict[str, str]:
    """
    Segment resume text into named buckets used by section-level RAG retrieval.
    """
    _trace("_extract_sections called")
    lines = text.split("\n")
    section_map: dict[str, list[str]] = {k: [] for k in _SECTION_HEADERS}
    current_section = "experience"

    for line in lines:
        matched = False
        for sec, pattern in _SECTION_HEADERS.items():
            if pattern.search(line):
                current_section = sec
                matched = True
                break
        if not matched:
            section_map[current_section].append(line)

    chunks = {k: "\n".join(v).strip() for k, v in section_map.items()}
    n = len(text)
    q = n // 4
    for i, key in enumerate(["skills", "experience", "education", "projects"]):
        if not chunks.get(key):
            chunks[key] = text[i * q: (i + 1) * q]

    return chunks

def extract(candidate_id: str, raw_text: str) -> ResumeData:
    """
    Orchestrate full 3-tier extraction and return normalized `ResumeData`.
    """
    _trace(f"extract start candidate_id={candidate_id}")
    tier1 = _tier1_extract(raw_text)
    tier = 1

    parsed, attempted_llm = _invoke_one_shot(raw_text)
    if attempted_llm:
        tier = 2

    # Always keep deterministic chunks as a fallback evidence source.
    tier1_chunks = dict(tier1.get("section_chunks", {}) or {})
    merged_chunks = dict(tier1_chunks)
    parsed_chunks = parsed.get("section_chunks") if isinstance(parsed.get("section_chunks"), dict) else {}
    if parsed_chunks:
        merged_chunks.update({k: str(v).strip() for k, v in parsed_chunks.items() if str(v).strip()})

    name = str(parsed.get("name") or "").strip() if isinstance(parsed.get("name"), str) else ""
    if not name:
        name = str(tier1.get("name", "") or "")
    email = str(parsed.get("email") or "").strip() if isinstance(parsed.get("email"), str) else ""
    if not email:
        email = str(tier1.get("email", "") or "")
    phone = str(parsed.get("phone") or "").strip() if isinstance(parsed.get("phone"), str) else ""
    if not phone:
        phone = str(tier1.get("phone", "") or "")

    exp = parsed.get("experience_years")
    experience_years = float(exp) if isinstance(exp, (int, float)) and float(exp) >= 0.0 else float(tier1.get("experience_years", 0.0) or 0.0)

    education = str(parsed.get("education") or "").strip() if isinstance(parsed.get("education"), str) else ""
    if not education:
        education = str(tier1.get("education", "") or "")

    parsed_keywords = parsed.get("keywords") if isinstance(parsed.get("keywords"), list) else []
    inferred_keywords = parsed.get("inferred_keywords") if isinstance(parsed.get("inferred_keywords"), list) else []
    keywords_candidates = (
        _to_skill_tokens(parsed_keywords)
        + _to_skill_tokens(inferred_keywords)
        + _to_skill_tokens(tier1.get("skills", []))
    )
    if merged_chunks.get("skills"):
        keywords_candidates += _to_skill_tokens(merged_chunks.get("skills", ""))
    inferred_from_context = _infer_mapped_skills_from_resume_context(raw_text, merged_chunks, max_items=30)
    keywords = _dedupe_skills(
        keywords_candidates,
        source_text=(raw_text + "\n" + (merged_chunks.get("skills", "") or "")),
        weighted_context=[
            merged_chunks.get("skills", ""),
            merged_chunks.get("projects", ""),
            merged_chunks.get("experience", ""),
            " ".join(inferred_from_context),
        ],
    )

    quals = parsed.get("qualifications") if isinstance(parsed.get("qualifications"), list) else []
    qualifications = [str(x).strip() for x in quals if str(x).strip()]

    if attempted_llm and (parsed_keywords or inferred_keywords):
        tier = 3

    _trace(
        f"extract done candidate_id={candidate_id} tier={tier} "
        f"keywords={len(keywords)} exp={experience_years}"
    )
    return ResumeData(
        candidate_id=candidate_id,
        raw_text=raw_text,
        name=name,
        email=email,
        phone=phone,
        skills=list(keywords),
        experience_years=float(experience_years or 0.0),
        education=education,
        qualifications=list(qualifications or []),
        section_chunks=dict(merged_chunks or {}),
        extraction_tier=tier,
    )
