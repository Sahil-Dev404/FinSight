"""Business logic for uploading, ingesting, listing, and deleting financial PDFs."""

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.api.schemas.request import DocumentUploadMetadata
from app.core.config import get_settings
from app.core.exceptions import (
    DocumentIngestionError,
    DocumentNotFoundError,
    DuplicateDocumentError,
    FileSizeLimitError,
    InputValidationError,
)
from app.core.logger import get_logger
from app.database.models import DocumentRecord
from app.ingestion.chunking import chunk_documents
from app.ingestion.loader import load_pdf
from app.ingestion.metadata import compute_file_hash, enrich_chunk_metadata
from app.ingestion.preprocessing import preprocess_documents
from app.vectorstore.vector_db import add_document_chunks, delete_document_chunks

logger = get_logger(__name__)


def _sanitize_filename(filename: str) -> str:
    """Strip directory components and unsafe characters from an uploaded filename."""
    base_name = Path(filename or "").name.strip()
    if not base_name:
        raise InputValidationError("Uploaded filename cannot be empty.")
    safe_name = re.sub(r"[^A-Za-z0-9._\- ]+", "_", base_name)
    return safe_name


def _write_processed_chunks_snapshot(
    chunks: list[Document],
    processed_path: Path,
) -> None:
    """Persist enriched chunks as JSON inside ``data/processed/`` for inspection/re-indexing."""
    processed_path.parent.mkdir(parents=True, exist_ok=True)
    payload = [
        {"page_content": chunk.page_content, "metadata": chunk.metadata}
        for chunk in chunks
    ]
    processed_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")


def _cleanup_failed_ingestion(
    *,
    document_id: str,
    raw_path: Path | None,
    delete_raw_on_error: bool,
    processed_path: Path | None,
    vector_store: Chroma | None,
    vectors_written: bool,
) -> None:
    """Roll back partial artifacts if ingestion fails partway through."""
    if vectors_written:
        try:
            delete_document_chunks(document_id, vector_store=vector_store)
        except Exception as exc:
            logger.warning("Rollback failed while deleting Chroma vectors: %s", exc)

    if processed_path and processed_path.exists():
        processed_path.unlink(missing_ok=True)

    if delete_raw_on_error and raw_path and raw_path.exists():
        raw_path.unlink(missing_ok=True)


def _ingest_pdf_path(
    db: Session,
    *,
    pdf_path: Path,
    source_filename: str,
    file_hash: str,
    file_size_bytes: int,
    metadata: DocumentUploadMetadata | None,
    processed_dir: Path,
    vector_store: Chroma | None,
    delete_raw_on_error: bool,
) -> DocumentRecord:
    """Shared ingestion pipeline from a validated PDF path to ChromaDB + SQLite."""
    document_id = f"doc_{file_hash[:16]}"
    processed_path = processed_dir / f"{document_id}_chunks.json"
    vectors_written = False

    try:
        raw_pages = load_pdf(pdf_path, source_filename=source_filename)
        total_pages = int(raw_pages[0].metadata.get("total_pages", len(raw_pages)))
        clean_pages = preprocess_documents(raw_pages)
        chunks = chunk_documents(clean_pages)
        enriched_chunks = enrich_chunk_metadata(
            chunks,
            source_filename=source_filename,
            document_id=document_id,
            document_name=metadata.document_name if metadata else None,
            company_name=metadata.company_name if metadata else None,
            financial_year=metadata.financial_year if metadata else None,
            document_type=metadata.document_type if metadata else None,
            file_hash=file_hash,
        )

        _write_processed_chunks_snapshot(enriched_chunks, processed_path)
        add_document_chunks(enriched_chunks, vector_store=vector_store)
        vectors_written = True

        first_meta = enriched_chunks[0].metadata
        record = DocumentRecord(
            document_id=document_id,
            document_name=str(first_meta["document_name"]),
            source_filename=source_filename,
            company_name=str(first_meta["company_name"]),
            financial_year=str(first_meta["financial_year"]),
            document_type=str(first_meta["document_type"]),
            file_hash=file_hash,
            file_size_bytes=file_size_bytes,
            total_pages=total_pages,
            total_chunks=len(enriched_chunks),
            raw_file_path=str(pdf_path),
            processed_file_path=str(processed_path),
            status="processed",
        )
        db.add(record)
        db.commit()
        db.refresh(record)
    except Exception:
        db.rollback()
        _cleanup_failed_ingestion(
            document_id=document_id,
            raw_path=pdf_path,
            delete_raw_on_error=delete_raw_on_error,
            processed_path=processed_path,
            vector_store=vector_store,
            vectors_written=vectors_written,
        )
        raise

    logger.info(
        "Ingested document_id=%s (%s, %d pages, %d chunks).",
        record.document_id,
        record.source_filename,
        record.total_pages,
        record.total_chunks,
    )
    return record


def ingest_uploaded_pdf(
    db: Session,
    *,
    filename: str,
    file_bytes: bytes,
    metadata: DocumentUploadMetadata | None = None,
    raw_dir: Path | None = None,
    processed_dir: Path | None = None,
    vector_store: Chroma | None = None,
) -> DocumentRecord:
    """Validate, deduplicate, save, and ingest an uploaded PDF byte payload."""
    settings = get_settings()
    safe_name = _sanitize_filename(filename)

    if Path(safe_name).suffix.lower() != ".pdf":
        raise InputValidationError(
            f"Unsupported file type '{Path(safe_name).suffix}'. Only PDF files are supported.",
            details={"filename": safe_name},
        )
    if not file_bytes:
        raise DocumentIngestionError(
            f"Uploaded PDF '{safe_name}' is empty (0 bytes).",
            details={"filename": safe_name},
        )
    if len(file_bytes) > settings.max_upload_size_bytes:
        raise FileSizeLimitError(
            f"File '{safe_name}' exceeds the {settings.max_upload_size_mb} MB upload limit.",
            details={"filename": safe_name, "size_bytes": len(file_bytes)},
        )

    file_hash = hashlib.sha256(file_bytes).hexdigest()
    existing = db.scalar(select(DocumentRecord).where(DocumentRecord.file_hash == file_hash))
    if existing is not None:
        raise DuplicateDocumentError(
            f"Document '{safe_name}' matches already-ingested document '{existing.document_name}'.",
            details={"document_id": existing.document_id},
        )

    target_raw_dir = raw_dir or settings.raw_data_path
    target_processed_dir = processed_dir or settings.processed_data_path
    target_raw_dir.mkdir(parents=True, exist_ok=True)

    raw_path = target_raw_dir / safe_name
    if raw_path.exists():
        raw_path = target_raw_dir / f"doc_{file_hash[:8]}_{safe_name}"
    raw_path.write_bytes(file_bytes)

    return _ingest_pdf_path(
        db,
        pdf_path=raw_path,
        source_filename=safe_name,
        file_hash=file_hash,
        file_size_bytes=len(file_bytes),
        metadata=metadata,
        processed_dir=target_processed_dir,
        vector_store=vector_store,
        delete_raw_on_error=True,
    )


def ingest_local_pdf(
    db: Session,
    *,
    file_path: str | Path,
    metadata: DocumentUploadMetadata | None = None,
    processed_dir: Path | None = None,
    vector_store: Chroma | None = None,
) -> DocumentRecord:
    """Ingest an existing PDF on disk (e.g. from CLI ingestion scripts)."""
    settings = get_settings()
    path = Path(file_path).resolve()
    file_hash = compute_file_hash(path)

    existing = db.scalar(select(DocumentRecord).where(DocumentRecord.file_hash == file_hash))
    if existing is not None:
        raise DuplicateDocumentError(
            f"Document '{path.name}' has already been ingested (document_id={existing.document_id}).",
            details={"document_id": existing.document_id},
        )

    target_processed_dir = processed_dir or settings.processed_data_path
    return _ingest_pdf_path(
        db,
        pdf_path=path,
        source_filename=path.name,
        file_hash=file_hash,
        file_size_bytes=path.stat().st_size,
        metadata=metadata,
        processed_dir=target_processed_dir,
        vector_store=vector_store,
        delete_raw_on_error=False,
    )


def list_documents(
    db: Session,
    *,
    company_name: str | None = None,
    financial_year: str | None = None,
    document_type: str | None = None,
) -> list[DocumentRecord]:
    """List ingested documents ordered newest first, with optional metadata filters."""
    stmt = select(DocumentRecord)

    if company_name and company_name.strip():
        stmt = stmt.where(DocumentRecord.company_name == company_name.strip())
    if financial_year and financial_year.strip():
        stmt = stmt.where(DocumentRecord.financial_year == financial_year.strip())
    if document_type and document_type.strip():
        stmt = stmt.where(DocumentRecord.document_type == document_type.strip().lower())

    stmt = stmt.order_by(DocumentRecord.created_at.desc())
    return list(db.scalars(stmt).all())


def get_document(db: Session, document_id: str) -> DocumentRecord:
    """Fetch a single DocumentRecord by ID or raise ``DocumentNotFoundError``."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        raise InputValidationError("document_id cannot be empty.")

    record = db.get(DocumentRecord, cleaned_id)
    if record is None:
        raise DocumentNotFoundError(
            f"Document '{cleaned_id}' was not found.",
            details={"document_id": cleaned_id},
        )
    return record


def delete_document(
    db: Session,
    document_id: str,
    *,
    vector_store: Chroma | None = None,
) -> int:
    """Delete a document from ChromaDB, disk snapshots, and SQLite."""
    record = get_document(db, document_id)
    deleted_vectors = delete_document_chunks(record.document_id, vector_store=vector_store)

    if record.processed_file_path:
        Path(record.processed_file_path).unlink(missing_ok=True)
    if record.raw_file_path:
        raw_path = Path(record.raw_file_path)
        if raw_path.exists():
            raw_path.unlink(missing_ok=True)

    db.delete(record)
    db.commit()

    logger.info(
        "Deleted document_id=%s (%s) and %d vector chunks.",
        record.document_id,
        record.source_filename,
        deleted_vectors,
    )
    return deleted_vectors
