"""
Shared document processing helpers used by both resume and JD streams.

This module intentionally lives directly under `processing/` because these
functions are cross-cutting and not specific to `processing/resumes` or
`processing/jd`.
"""
from __future__ import annotations

import io
import logging
from pathlib import Path

logger = logging.getLogger(__name__)


def parse_file_bytes_to_text(raw_bytes: bytes, filename: str) -> str:
    """
    Convert raw file bytes to plain text for downstream extraction.

    Supported behavior:
    - PDF files: PyMuPDF first; fall back to `unstructured` if needed.
    - Other files: decoded as UTF-8 with replacement.
    """
    try:
        suffix = Path(filename).suffix.lower()
        if suffix == ".pdf":
            try:
                import fitz  # PyMuPDF

                doc = fitz.open(stream=raw_bytes, filetype="pdf")
                pages: list[str] = []
                for page in doc:
                    pages.append(page.get_text("text"))
                doc.close()
                text = "\n".join(pages).strip()
                if text:
                    return text
            except Exception as e:
                logger.info("PyMuPDF parse failed for %s; falling back to unstructured: %s", filename, e)

            try:
                from unstructured.partition.auto import partition

                elements = partition(file=io.BytesIO(raw_bytes), content_type="application/pdf")
                return "\n".join(str(e) for e in elements)
            except Exception as e:
                logger.error("Unstructured parse failed for %s: %s", filename, e)
                return raw_bytes.decode("utf-8", errors="replace")
        return raw_bytes.decode("utf-8", errors="replace")
    except Exception as e:
        logger.error("Failed to parse %s: %s", filename, e)
        return raw_bytes.decode("utf-8", errors="replace")


def metadata_path(metadata, fallback: str) -> str:
    """
    Normalize metadata path extraction across dict/json-like metadata objects.
    """
    def _clean(v) -> str:
        return str(v).strip().strip('"').strip("'")

    if metadata is None:
        return fallback
    try:
        return _clean(metadata["path"])
    except Exception:
        try:
            return _clean(metadata.get("path", fallback))
        except Exception:
            return fallback


def metadata_modified_at(metadata) -> int:
    """
    Extract `modified_at` as int from connector metadata.
    Returns 0 for missing/malformed metadata.
    """
    if metadata is None:
        return 0
    try:
        return int(metadata["modified_at"])
    except Exception:
        try:
            return int(metadata.get("modified_at", 0))
        except Exception:
            return 0
