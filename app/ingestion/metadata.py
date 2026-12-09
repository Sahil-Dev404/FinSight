"""Metadata extraction, normalization, and enrichment for financial document chunks."""

import hashlib
import re
from pathlib import Path
from typing import Any

from langchain_core.documents import Document

from app.core.exceptions import DocumentIngestionError, InputValidationError
from app.core.logger import get_logger

logger = get_logger(__name__)

_YEAR_PATTERN = re.compile(r"(?:FY)?(20\d{2})", re.IGNORECASE)
_STOP_TOKENS = {
    "annual",
    "quarterly",
    "report",
    "transcript",
    "earnings",
    "call",
    "financial",
    "statement",
    "statements",
    "10k",
    "10q",
    "fy",
}

ALLOWED_DOCUMENT_TYPES = {
    "annual_report",
    "quarterly_report",
    "earnings_transcript",
    "financial_document",
}


def compute_file_hash(file_path: str | Path) -> str:
    """Compute a SHA-256 hex digest for a file without loading it all into memory."""
    path = Path(file_path)
    if not path.exists() or not path.is_file():
        raise InputValidationError(
            f"Cannot hash missing file: {path.name}",
            details={"path": str(path)},
        )

    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(8192), b""):
            digest.update(block)
    return digest.hexdigest()


def _normalize_financial_year(value: str | int | None) -> str:
    """Normalize year values like 'FY2026' or 2026 into '2026', or '' if absent."""
    if value is None:
        return ""
    raw = str(value).strip()
    if not raw:
        return ""
    match = _YEAR_PATTERN.search(raw)
    return match.group(1) if match else raw


def _infer_document_type(stem: str) -> str:
    """Infer a standard document type from filename keywords."""
    lowered = stem.lower()
    if any(token in lowered for token in ("annual", "10-k", "10k")):
        return "annual_report"
    if any(token in lowered for token in ("quarter", "10-q", "10q", "q1", "q2", "q3", "q4")):
        return "quarterly_report"
    if any(token in lowered for token in ("transcript", "earnings_call", "earnings-call")):
        return "earnings_transcript"
    return "financial_document"


def _infer_company_name(stem: str) -> str:
    """Infer company name from leading filename tokens before year/report keywords."""
    tokens = re.split(r"[\s_\-]+", stem)
    company_tokens: list[str] = []
    for token in tokens:
        cleaned = token.strip()
        if not cleaned:
            continue
        if _YEAR_PATTERN.fullmatch(cleaned) or cleaned.lower() in _STOP_TOKENS:
            break
        company_tokens.append(cleaned)

    if not company_tokens:
        return "Unknown"
    return " ".join(part.capitalize() if part.islower() else part for part in company_tokens)


def infer_metadata_from_filename(filename: str) -> dict[str, str]:
    """Derive fallback document metadata from an uploaded PDF filename."""
    stem = Path(filename).stem
    document_name = re.sub(r"[\s_]+", " ", stem).strip() or filename
    return {
        "document_name": document_name,
        "company_name": _infer_company_name(stem),
        "financial_year": _normalize_financial_year(stem),
        "document_type": _infer_document_type(stem),
    }


def _sanitize_chroma_metadata(raw_metadata: dict[str, Any]) -> dict[str, str | int | float | bool]:
    """Ensure every metadata value uses ChromaDB-supported primitive types (no None)."""
    sanitized: dict[str, str | int | float | bool] = {}
    for key, value in raw_metadata.items():
        if value is None:
            sanitized[key] = ""
        elif isinstance(value, (str, int, float, bool)):
            sanitized[key] = value
        else:
            sanitized[key] = str(value)
    return sanitized


def enrich_chunk_metadata(
    chunks: list[Document],
    *,
    source_filename: str,
    document_id: str,
    document_name: str | None = None,
    company_name: str | None = None,
    financial_year: str | int | None = None,
    document_type: str | None = None,
    file_hash: str | None = None,
) -> list[Document]:
    """Attach required Section 6.3 metadata and unique ``chunk_id`` to every chunk.

    Caller-supplied metadata takes precedence; missing fields fall back to generic
    filename inference so uploads work seamlessly even without optional form fields.
    """
    if not chunks:
        raise DocumentIngestionError("Cannot enrich metadata for an empty chunk list.")
    if not document_id or not document_id.strip():
        raise InputValidationError("document_id must be a non-empty string.")

    inferred = infer_metadata_from_filename(source_filename)
    resolved_doc_name = (document_name or "").strip() or inferred["document_name"]
    resolved_company = (company_name or "").strip() or inferred["company_name"]
    resolved_year = _normalize_financial_year(financial_year) or inferred["financial_year"]
    resolved_type = (document_type or "").strip().lower() or inferred["document_type"]
    if resolved_type not in ALLOWED_DOCUMENT_TYPES:
        raise InputValidationError(
            f"Unsupported document_type '{resolved_type}'. "
            f"Allowed: {sorted(ALLOWED_DOCUMENT_TYPES)}",
            details={"document_type": resolved_type},
        )

    enriched: list[Document] = []
    for idx, chunk in enumerate(chunks):
        chunk_index = int(chunk.metadata.get("chunk_index", idx))
        page_number = int(chunk.metadata.get("page_number", 0))
        chunk_id = f"{document_id}_chunk_{chunk_index:04d}"

        merged = {
            "document_id": document_id,
            "document_name": resolved_doc_name,
            "company_name": resolved_company,
            "financial_year": resolved_year,
            "document_type": resolved_type,
            "page_number": page_number,
            "total_pages": int(chunk.metadata.get("total_pages", 0)),
            "chunk_index": chunk_index,
            "chunk_id": chunk_id,
            "source_filename": source_filename,
            "file_hash": file_hash or "",
        }
        enriched.append(
            Document(
                page_content=chunk.page_content,
                metadata=_sanitize_chroma_metadata(merged),
            )
        )

    logger.info(
        "Enriched metadata for %d chunks (document_id=%s, company=%s, year=%s, type=%s).",
        len(enriched),
        document_id,
        resolved_company,
        resolved_year or "N/A",
        resolved_type,
    )
    return enriched
