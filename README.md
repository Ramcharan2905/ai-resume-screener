# Real-Time Adaptive Resume Screening System

A real-time AI resume screening pipeline that continuously ingests resumes, job descriptions, and recruiter feedback, then updates candidate rankings and explanations live.

---

## Architecture

![Architecture](assets/architecture.png)

![Architecture](assets/hybrid_resume_screening.svg)

---

## Demo Video

- [Demo 1](assets/demo1.mp4)
in assets/demo1.mp4

- [Demo 2](assets/demo2.mp4)
in assets/demo2.mp4
---

## Quick Start

### 1) Install dependencies

```bash
pip install -r requirements.txt
python -m spacy download en_core_web_sm
```

### 2) Create environment file

```bash
cp .env.example .env
```

Then edit `.env`:
- Set `GEMINI_API_KEY=...` (required if using `gemini` or `auto` backend).
- Optional: set `HF_TOKEN=...` for Hugging Face authenticated access if needed.
- Choose backend with `LLM_BACKEND`:
  - `local` -> local model only
  - `gemini` -> Gemini first (with local fallback in client path)
  - `auto` -> Gemini first, then local fallback

### 3) Ensure model folders are present

- `models/bge-small-en-v1.5`
- `models/cross-encoder-stsb-roberta-base`
- `models/flan-t5-base`

### 4) Place input files

```text
data/
├── resumes/            # Resume PDFs
├── job_descriptions/   # JD file(s)
└── feedback/           # Recruiter feedback CSV
```

Feedback CSV format:

```csv
candidate_id,score
abcd1234,85
```

### 5) Run

```bash
streamlit run main.py
```

---

## What This System Solves

Most ATS-style workflows are static: they match keywords once, sort once, and stop there.

This system is designed for **continuous decision support**:
- new resume arrives -> ranking updates,
- JD changes -> ranking and explanations refresh,
- recruiter feedback arrives -> scoring behavior adapts.

So the core shift is from batch filtering to a **reactive ranking engine**.

---

## Core Design Philosophy

The project is built around five principles:

1. **Reactive updates over batch reruns**
- only recompute what changed.

2. **Hybrid retrieval over single-signal matching**
- semantic and lexical retrieval both matter.

3. **Bounded compute windows for real-time behavior**
- focus heavy work on top windows, not full corpus every event.

4. **Explainability as a first-class output**
- ranking without reasoning is not enough for hiring use.

5. **Online adaptation from feedback**
- recruiter preferences are dynamic, so weights must evolve.

---

## End-to-End Flow (Detailed, Logic-First)

## 1) Ingestion and Event Triggers

The pipeline watches three live data sources:
- resumes,
- job descriptions,
- recruiter feedback rows.

Each source triggers a different branch:

- **Resume event**: parse + enrich + upsert + incremental rerank (if JD exists).
- **JD event**: recompute active query context + full rerank + explanation refresh.
- **Feedback event**: update scoring weights + rerank using new preference profile.

This keeps the system synchronized with real-world workflow changes.

## 2) Document Understanding Layer

### Resume understanding

Each resume is transformed into two tightly connected forms:

- **Structured form**:
  - contact and profile signals,
  - skills/keywords,
  - experience estimate,
  - education and qualifications,
  - section chunks (skills, experience, education, projects).

- **Semantic form**:
  - full-resume dense embedding,
  - section-level embeddings for important chunks.

How structured extraction is done:
- first, deterministic parsing extracts reliable baseline signals (regex/heuristics/spaCy),
- then a local LLM prompt refines and enriches fields in one pass,
- if output quality/format is weak, repair logic normalizes it to expected structure.

How semantic representation is done:
- text is embedded using **`bge-small-en-v1.5`**,
- same embedding space is used downstream for retrieval, matching, and section-level evidence selection.

### JD understanding

Each job description is similarly transformed into:

- role/requirement structure,
- minimum experience needed,
- normalized skill representation,
- full semantic vector,
- skill-focused semantic vector.

JD understanding follows the same philosophy:
- deterministic extraction builds a stable baseline,
- LLM enrichment/repair improves requirement clarity,
- embeddings (again with **bge-small**) create semantic query representations.

The skill-focused representation helps distinguish:
- “general text similarity” from
- “requirement-specific fit”.

## 3) Candidate Retrieval Layer

Retrieval happens in two parallel signals:

- **Dense retrieval (semantic)** using vector similarity with TopK retrieval.
- **Sparse retrieval (lexical)** using BM25.

These two rankings are fused using **Reciprocal Rank Fusion (RRF)**.

Important: fusion is **rank-based, not score-based**.
That makes it robust when dense and sparse raw scores live on different scales or one signal becomes noisy.

## 4) Hybrid Scoring Layer

After retrieval, each candidate in the shortlisted window is scored using multiple signals:
- semantic alignment,
- skill alignment quality,
- experience suitability,
- lexical ATS relevance.

The final hybrid stage is not just a plain weighted sum; it also includes:
- interaction/synergy behavior,
- penalties for missing requirements,
- calibrated signal blending.

This improves ranking separation among candidates that look similar under one metric.

At this stage, each candidate has a **Hybrid score**.

## 5) Precision Reranking Layer

The top shortlisted candidates are re-evaluated by a cross-encoder.

Why this layer exists:
- bi-encoder/vector retrieval is fast but approximate,
- cross-encoder is slower but more precise on small windows.

This gives a practical quality-latency balance: fast global retrieval + precise local reranking.

Final ranking score is computed as a trainable blend:

- `final_score = w_ce * cross_encoder_score + w_hybrid * hybrid_score`
- initial values:
  - `w_ce = 0.30`
  - `w_hybrid = 0.70`

Both `w_ce` and `w_hybrid` are adaptive and updated through recruiter feedback (bounded + normalized).

## 6) Explainability Layer (RAG Style)

For top candidates, the system retrieves the most relevant resume sections and generates structured explanation outputs:
- matched skills,
- missing skills,
- bonus strengths,
- grounded narrative reasoning.

Reliability protections are built in:
- malformed output repair,
- low-quality detection,
- fallback generation path,
- confidence scoring based on evidence and structure.

Fallback chain for explanation generation is explicit:
- first try **Gemini 2.5** (`gemini-2.5-flash` when configured),
- if Gemini path fails or is unavailable, fallback to local LLM path,
- if LLM outputs are still invalid/weak, use deterministic explanation logic from extracted evidence.

So explanation quality is actively controlled, not blindly accepted.

## 7) Feedback Learning Layer

Recruiter feedback is treated as online supervision.

For each feedback event, the system:
- compares human score vs model prediction,
- updates component weights in bounded steps,
- normalizes the updated weight profile,
- reruns ranking for the active JD context.

Core update logic:
- prediction:
  - `prediction = Σ (weight_i * component_i)`
- error:
  - `error = feedback_score - prediction`
- per-weight update (bounded):
  - `weight_i_new = weight_i_old + lr * confidence * (error / 100) * component_strength_i`
- then clamp each weight to safe bounds and normalize so all weights sum to 1.

For final score blending, we also train:
- `final_prediction = w_ce * ce_score + w_hybrid * hybrid_score`
- `w_ce_new = w_ce_old + lr * confidence * (feedback_error/100) * ce_strength`
- `w_hybrid_new = w_hybrid_old + lr * confidence * (feedback_error/100) * hybrid_strength`
- then clamp + normalize so `w_ce + w_hybrid = 1`.

This creates a stable adaptation loop: responsive enough to learn, constrained enough to avoid erratic jumps.

---

## Why Incremental Ranking Is the Biggest Strength

The strongest engineering differentiator in this project is the incremental update strategy.

Instead of full reranking for every small event, the system reuses cached windows and updates only impacted candidates when possible.

Conceptual complexity contrast:
- incremental bounded path: around `O(K log K)`
- naive global rerank path: around `O(N log N)`

This is what enables live responsiveness during ongoing intake.

---

## What Happens on Each Event Type

### A) New or updated resume

- Parse and enrich only that resume.
- Insert/update candidate in cached retrieval window.
- Refresh affected hybrid scores.
- Recompute precision scores only where needed.
- Regenerate explanations only when top explanation window is affected.

### B) New or updated JD

- Build fresh active JD context.
- Perform full retrieval/ranking pass for that query.
- Reset or refresh scoped caches tied to previous JD fingerprint.
- Regenerate top explanations in new query context.

### C) Recruiter feedback row

- Validate score.
- Read candidate component breakdown.
- Update adaptive weights.
- Rerank with updated weight profile.
- Refresh top explanations if ranking window changes.

---

## System Components (Responsibility Map)

```text
main.py
  Bootstraps shared runtime, starts streaming pipeline, launches UI.

pipeline/
  Defines reactive graph behavior and event-specific orchestration.

processing/
  Handles document parsing, structured extraction, and semantic enrichment.

ranking/
  Implements retrieval, fusion, scoring, incremental updates, and reranking.

rag/
  Generates grounded explanations and confidence/reliability signals.

ui/
  Displays live ranking, breakdowns, explanations, and feedback controls.

utils/
  Central config, model invocation abstraction, and skill normalization logic.
```

---

## UI Behavior

The dashboard provides:
- live candidate/ranking status,
- score decomposition,
- candidate detail and extracted context,
- explanation + confidence,
- recruiter feedback submission,
- adaptive weight visibility.

The UI auto-refreshes to reflect streaming updates without manual reruns.

---

## Current Tradeoffs

Current implementation intentionally prioritizes demo-speed responsiveness:

1. Resume objects and vectors are kept in memory for fast local access.
2. BM25 scoring is often recalculated on bounded windows during incremental flows.

These are practical for hackathon/demo settings, with clear future scale paths.

---

## Future Improvements (Next Major Upgrades)

1. **Move from in-memory storage to vector index database / persistent retrieval layer**
- improves persistence,
- enables horizontal scaling,
- better suited for larger multi-user deployments.

2. **Implement true incremental BM25 corpus maintenance over all resumes**
- current approach recalculates BM25 over Top-K windows in many update paths,
- full incremental corpus indexing would improve global lexical consistency and large-scale retrieval behavior.

---

## Security Note

Do not store real API secrets in tracked files.
If real keys were committed earlier, rotate them immediately and replace with placeholders.

---

## Final Summary

This project is a full streaming ranking system for hiring workflows, combining:
- real-time ingestion,
- hybrid retrieval,
- precision reranking,
- grounded explanation with confidence,
- and online adaptation from recruiter feedback.

It is designed to be both technically robust and practically usable for live hiring decision support.
