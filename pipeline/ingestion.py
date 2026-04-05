"""
Pathway ingestion layer for all filesystem-backed live streams.

Streams managed here:
- Resume files (binary) from `RESUME_DIR`.
- Job description files (binary) from `JD_DIR`.
- Recruiter feedback rows (CSV) from `FEEDBACK_DIR`.

Operational note:
- The Pathway graph keeps a single active JD/feedback stream view.
- The helper functions in this module (`keep_only_file`, `clear_feedback_files`)
  do perform filesystem cleanup and are invoked by the pipeline on JD updates.
"""
from __future__ import annotations

import os
from pathlib import Path

import pathway as pw
from utils.config import RESUME_DIR, JD_DIR, FEEDBACK_DIR


def _trace(msg: str) -> None:
    return


class ResumeSchema(pw.Schema):
    data: bytes  # Raw file bytes. Parsed later in enrichment/orchestration.


class JobDescriptionSchema(pw.Schema):
    data: bytes  # Raw JD file bytes.


class FeedbackSchema(pw.Schema):
    """Schema for recruiter feedback stream rows."""
    candidate_id: str
    score: float


def build_resume_stream() -> pw.Table:
    """
    Build streaming table for resume files.

    Pathway emits file updates reactively, so downstream UDFs run on new uploads
    and modifications without restarting the app.
    """
    return pw.io.fs.read(
        RESUME_DIR,
        format="binary",
        mode="streaming",
        with_metadata=True,
    )


def build_jd_stream() -> pw.Table:
    """
    Build streaming table for job-description files.

    Any file write in JD directory triggers reactive reranking downstream.
    """
    return pw.io.fs.read(
        JD_DIR,
        format="binary",
        mode="streaming",
        with_metadata=True,
    )


def build_feedback_stream() -> pw.Table:
    """
    Build streaming table for recruiter feedback CSV rows.

    Expected columns:
    - candidate_id
    - score
    """
    return pw.io.fs.read(
        FEEDBACK_DIR,
        format="csv",
        schema=FeedbackSchema,
        mode="streaming",
        with_metadata=True,
    )


class StreamBundle:
    """Container for the three active Pathway stream tables."""

    def __init__(self):
        self.resumes: pw.Table = build_resume_stream()
        self.job_descriptions: pw.Table = build_jd_stream()
        self.feedback: pw.Table = build_feedback_stream()


def _list_files(directory: str) -> list[Path]:
    """Return top-level regular files in a directory."""
    base = Path(directory)
    if not base.exists():
        return []
    return [p for p in base.iterdir() if p.is_file()]


def keep_only_file(directory: str, keep_path: str) -> list[str]:
    """
    Delete all top-level files in `directory` except `keep_path`.

    Returns:
        list[str]: removed file names.
    """
    keep_resolved = Path(keep_path).resolve()
    removed: list[str] = []
    for p in _list_files(directory):
        try:
            if p.resolve() == keep_resolved:
                continue
            p.unlink(missing_ok=True)
            removed.append(p.name)
        except Exception:
            pass
    return removed


def clear_feedback_files() -> list[str]:
    """Delete all feedback files and return removed file names."""
    removed: list[str] = []
    for p in _list_files(FEEDBACK_DIR):
        try:
            p.unlink(missing_ok=True)
            removed.append(p.name)
        except Exception:
            pass
    return removed


def create_streams() -> StreamBundle:
    """Build all streams once and log initial filesystem state."""
    
    for d in [RESUME_DIR, JD_DIR, FEEDBACK_DIR]:
        Path(d).mkdir(parents=True, exist_ok=True)
        
    _trace(
        f"watching directories: resumes='{RESUME_DIR}', jd='{JD_DIR}', feedback='{FEEDBACK_DIR}'"
    )
    _trace(
        f"initial files: resumes={len(_list_files(RESUME_DIR))}, "
        f"jd={len(_list_files(JD_DIR))}, feedback={len(_list_files(FEEDBACK_DIR))}"
    )
    return StreamBundle()
