"""
Skill canonicalization map shared across JD/resume extraction and ranking.
"""

from __future__ import annotations

import re


_LEGACY_SKILL_SYNONYMS: dict[str, list[str]] = {
    "machine learning": ["ml", "statistical learning", "predictive modelling"],
    "deep learning": ["dl", "neural networks", "ann", "dnn"],
    "tensorflow": ["tf", "tensorflow2", "tf2"],
    "pytorch": ["torch"],
    "keras": ["tf.keras"],
    "scikit-learn": ["sklearn", "scikit learn"],
    "mlops": ["ml ops", "model deployment", "model serving", "model ops"],
    "nlp": ["natural language processing", "text mining", "computational linguistics"],
    "computer vision": ["cv", "image recognition", "object detection"],
    "reinforcement learning": ["rl", "deep rl", "drl"],
    "llm": ["large language model", "foundation model", "gpt", "language model"],
    "rag": ["retrieval augmented generation", "retrieval-augmented generation"],
    "transformers": ["attention mechanism", "bert", "gpt", "t5", "huggingface"],
    "huggingface": ["hugging face", "hf transformers"],
    "python": ["py", "python3", "python 3"],
    "sql": ["mysql", "postgresql", "postgres", "sqlite", "tsql", "plsql"],
    "spark": ["apache spark", "pyspark", "spark streaming"],
    "kafka": ["apache kafka", "kafka streams"],
    "airflow": ["apache airflow"],
    "dbt": ["data build tool"],
    "etl": ["data pipeline", "data integration", "elt"],
    "data engineering": ["data pipeline engineering", "data infrastructure"],
    "aws": ["amazon web services", "amazon aws", "ec2", "s3", "sagemaker"],
    "gcp": ["google cloud", "google cloud platform", "bigquery", "vertex ai"],
    "azure": ["microsoft azure", "azure ml"],
    "docker": ["containerization", "containers"],
    "kubernetes": ["k8s", "container orchestration"],
    "ci/cd": ["continuous integration", "continuous deployment", "devops pipeline"],
    "javascript": ["js", "es6", "es2015"],
    "typescript": ["ts"],
    "react": ["reactjs", "react.js"],
    "node.js": ["nodejs", "node"],
    "fastapi": ["fast api"],
    "rest api": ["restful api", "rest", "restful", "api design"],
    "graphql": ["graph ql"],
    "git": ["github", "gitlab", "version control"],
    "linux": ["unix", "bash", "shell scripting"],
    "pandas": ["pd"],
    "numpy": ["np"],
    "data analysis": ["data analytics", "exploratory data analysis", "eda"],
    "data visualisation": ["data visualization", "dashboarding", "tableau", "power bi", "plotly"],
    "statistics": ["statistical analysis", "hypothesis testing", "probability"],
    "a/b testing": ["ab testing", "experiment design", "split testing"],
    "agile": ["scrum", "kanban", "sprint planning"],
    "communication": ["presentation skills", "stakeholder management"],
    "leadership": ["team lead", "tech lead", "people management"],
}

_DOMAIN_SKILLS: dict[str, dict[str, list[str]]] = {
    "tech": {
        "programming_languages": ["python", "java", "c", "c++", "javascript", "typescript", "go", "ruby", "php", "r", "kotlin", "swift", "scala", "rust"],
        "python_ecosystem": ["django", "flask", "fastapi", "pandas", "numpy", "scipy", "matplotlib", "seaborn", "jupyter", "streamlit"],
        "java_ecosystem": ["spring", "spring boot", "hibernate", "maven", "gradle"],
        "web_frontend": ["html", "css", "javascript", "react", "angular", "vue", "bootstrap", "tailwind", "sass", "webpack"],
        "web_backend": ["node.js", "express", "django", "flask", "spring boot", "laravel", "asp.net"],
        "databases": ["mysql", "postgresql", "mongodb", "redis", "oracle", "sqlite", "cassandra", "dynamodb", "firebase"],
        "cloud": ["aws", "azure", "gcp", "firebase", "heroku", "digitalocean"],
        "devops": ["docker", "kubernetes", "jenkins", "terraform", "ansible", "ci/cd", "helm", "prometheus", "grafana"],
        "tools": ["git", "github", "gitlab", "bitbucket", "linux", "bash", "postman", "npm", "yarn"],
        "testing": ["unit testing", "integration testing", "selenium", "pytest", "junit", "cypress"],
        "security": ["cybersecurity", "penetration testing", "network security", "encryption", "ethical hacking", "owasp"],
    },
    "data_science_ai": {
        "machine_learning": ["supervised learning", "unsupervised learning", "reinforcement learning", "classification", "regression", "clustering"],
        "deep_learning": ["cnn", "rnn", "lstm", "transformers", "gan", "autoencoders"],
        "frameworks": ["tensorflow", "pytorch", "keras", "scikit-learn", "xgboost", "lightgbm", "huggingface"],
        "data_analysis": ["data cleaning", "data wrangling", "feature engineering", "eda", "data preprocessing"],
        "visualization": ["tableau", "power bi", "matplotlib", "seaborn", "plotly", "dash"],
        "big_data": ["hadoop", "spark", "hive", "kafka", "flink"],
        "nlp": ["tokenization", "stemming", "lemmatization", "sentiment analysis", "text classification", "named entity recognition"],
        "tools": ["python", "r", "sql", "excel", "jupyter", "colab"],
    },
    "accounting_finance": {
        "accounting_core": ["bookkeeping", "ledger", "trial balance", "balance sheet", "profit and loss", "cash flow"],
        "taxation": ["gst", "income tax", "vat", "corporate tax", "tax audit", "tax planning"],
        "finance": ["financial analysis", "budgeting", "forecasting", "cost accounting", "valuation", "portfolio management"],
        "banking": ["retail banking", "investment banking", "loan processing", "credit analysis", "risk management"],
        "audit": ["internal audit", "external audit", "compliance", "risk assessment", "forensic accounting"],
        "tools": ["tally", "quickbooks", "sap", "excel", "oracle financials"],
    },
    "hr_management": {
        "recruitment": ["talent acquisition", "candidate screening", "interviewing", "onboarding", "headhunting"],
        "employee_relations": ["conflict resolution", "employee engagement", "retention", "grievance handling"],
        "operations": ["payroll", "attendance", "leave management", "benefits administration"],
        "performance": ["performance appraisal", "kpi tracking", "goal setting"],
        "compliance": ["labor laws", "hr compliance", "policies", "legal compliance"],
        "tools": ["hrms", "sap hr", "workday", "excel", "zoho people"],
    },
    "marketing_sales": {
        "digital_marketing": ["seo", "sem", "ppc", "email marketing", "affiliate marketing", "content marketing"],
        "social_media": ["facebook ads", "instagram ads", "linkedin ads", "twitter marketing", "youtube marketing"],
        "analytics": ["google analytics", "campaign tracking", "conversion optimization", "a/b testing"],
        "content": ["content writing", "copywriting", "blogging", "storytelling", "script writing"],
        "sales": ["lead generation", "negotiation", "crm", "customer acquisition", "sales funnel"],
        "tools": ["hubspot", "salesforce", "google ads", "mailchimp"],
    },
    "arts_creative": {
        "design": ["graphic design", "ui design", "ux design", "illustration", "branding", "typography"],
        "media": ["video editing", "animation", "motion graphics", "photography", "cinematography"],
        "writing": ["creative writing", "copywriting", "script writing", "blogging", "editing"],
        "tools": ["photoshop", "illustrator", "figma", "canva", "after effects", "premiere pro", "blender"],
    },
    "engineering": {
        "mechanical": ["cad", "solidworks", "autocad", "manufacturing", "thermodynamics", "fluid mechanics"],
        "electrical": ["circuit design", "power systems", "embedded systems", "control systems", "signal processing"],
        "civil": ["structural engineering", "construction management", "autocad", "surveying", "geotechnical engineering"],
        "electronics": ["vlsi", "microcontrollers", "pcb design", "iot", "embedded c"],
        "tools": ["matlab", "ansys", "simulink", "labview"],
    },
    "healthcare": {
        "medical": ["diagnosis", "patient care", "clinical research", "medical procedures"],
        "pharmacy": ["drug dispensing", "pharmacology", "clinical trials"],
        "nursing": ["patient monitoring", "care planning", "emergency care"],
        "tools": ["ehr", "medical software", "hospital management systems"],
    },
    "education": {
        "teaching": ["lesson planning", "classroom management", "curriculum development", "instructional design"],
        "evaluation": ["assessment", "grading", "feedback", "testing"],
        "tools": ["ms office", "google classroom", "moodle"],
    },
    "legal": {
        "law": ["legal research", "litigation", "contract drafting", "compliance law", "corporate law"],
        "documentation": ["legal writing", "case analysis", "documentation"],
    },
    "general_skills": {
        "soft_skills": ["communication", "teamwork", "leadership", "adaptability", "problem solving", "critical thinking"],
        "management": ["project management", "time management", "decision making", "strategic planning", "risk management"],
    },
}


def _norm(text: str) -> str:
    return " ".join(str(text or "").strip().lower().split())


def _variant_aliases(term: str) -> set[str]:
    term = _norm(term)
    out: set[str] = set()
    if not term:
        return out
    compact = term.replace(" ", "").replace(".", "").replace("-", "")
    if compact and compact != term:
        out.add(compact)
    if "." in term:
        out.add(term.replace(".", ""))
    if "-" in term:
        out.add(term.replace("-", " "))
    return out


def _build_skill_synonyms() -> dict[str, list[str]]:
    merged: dict[str, set[str]] = {}

    for canonical, aliases in _LEGACY_SKILL_SYNONYMS.items():
        c = _norm(canonical)
        if not c:
            continue
        merged.setdefault(c, set()).update(_norm(a) for a in aliases if _norm(a))
        merged[c].update(_variant_aliases(c))

    for domain in _DOMAIN_SKILLS.values():
        for terms in domain.values():
            for term in terms:
                c = _norm(term)
                if not c:
                    continue
                merged.setdefault(c, set()).update(_variant_aliases(c))

    return {k: sorted(v - {k}) for k, v in merged.items()}


SKILL_SYNONYMS: dict[str, list[str]] = _build_skill_synonyms()

_REVERSE: dict[str, str] = {}
for canonical, aliases in SKILL_SYNONYMS.items():
    _REVERSE.setdefault(canonical.lower(), canonical)
    for alias in aliases:
        _REVERSE.setdefault(alias.lower(), canonical)

_CANONICAL_TO_TERMS: dict[str, tuple[str, ...]] = {}
for canonical, aliases in SKILL_SYNONYMS.items():
    terms = {canonical}
    terms.update(a for a in aliases if a)
    _CANONICAL_TO_TERMS[canonical] = tuple(sorted({t.lower() for t in terms if _norm(t)}))

_TOKEN_BOUNDARY = r"(?<![a-z0-9]){term}(?![a-z0-9])"


def _build_compiled_patterns() -> list[tuple[str, re.Pattern]]:
    compiled: list[tuple[str, re.Pattern]] = []
    for canonical, terms in _CANONICAL_TO_TERMS.items():
        if not terms:
            continue
        ordered_terms = sorted(set(terms), key=len, reverse=True)
        alternation = "|".join(
            _TOKEN_BOUNDARY.format(term=re.escape(term))
            for term in ordered_terms
        )
        if not alternation:
            continue
        compiled.append((canonical, re.compile(alternation)))
    return compiled


_COMPILED_PATTERNS: list[tuple[str, re.Pattern]] = _build_compiled_patterns()


def normalise_skill(skill: str) -> str:
    """Return canonical skill form, or a normalized lowercase fallback."""
    s = _norm(skill)
    return _REVERSE.get(s, s)


def normalise_skill_list(skills: list[str]) -> set[str]:
    """Normalize a list into a de-duplicated set of canonical skills."""
    return {normalise_skill(s) for s in skills if _norm(s)}


def expand_skill(skill: str) -> set[str]:
    """Return canonical skill plus all known aliases for broad matching."""
    canonical = normalise_skill(skill)
    aliases = SKILL_SYNONYMS.get(canonical, [])
    return {canonical} | {a.lower() for a in aliases}


def infer_skills_from_weighted_texts(
    weighted_texts: list[tuple[str, float]],
    max_items: int = 30,
    min_score: float = 1.0,
) -> list[str]:
    """
    Infer canonical skills from one or more text blocks with per-block weight.
    """
    if not weighted_texts:
        return []

    scores: dict[str, float] = {}
    for text, weight in weighted_texts:
        w = float(weight or 0.0)
        if w <= 0.0:
            continue
        normalized = " ".join(str(text or "").lower().split())
        if not normalized:
            continue
        for canonical, pattern in _COMPILED_PATTERNS:
            hits = len(pattern.findall(normalized))
            if hits > 0:
                scores[canonical] = scores.get(canonical, 0.0) + (w * hits)

    ranked = sorted(scores.items(), key=lambda x: x[1], reverse=True)
    return [skill for skill, score in ranked if score >= min_score][:max_items]
