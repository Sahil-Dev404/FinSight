"""Pytest suite for Stage 2 document ingestion modules."""

from pathlib import Path

import pytest

from app.core.config import BASE_DIR
from app.core.exceptions import DocumentIngestionError, FileSizeLimitError, InputValidationError
from app.ingestion.chunking import chunk_documents
from app.ingestion.loader import load_pdf
from app.ingestion.metadata import (
    compute_file_hash,
    enrich_chunk_metadata,
    infer_metadata_from_filename,
)
from app.ingestion.preprocessing import clean_text, preprocess_documents

SAMPLE_PDF = BASE_DIR / "data" / "raw" / "apple_2026_annual_report.pdf"


def test_clean_text_preserves_financial_figures() -> None:
    raw = "ﬁnancial\u200b   results:\r\nRevenue\xa0\xa0$ 478,834\t15.0%  (1,234)\r\n\r\n\r\nEnd"
    cleaned = clean_text(raw)
    assert cleaned == "financial results:\nRevenue $ 478,834 15.0% (1,234)\n\nEnd"


def test_loader_rejects_invalid_files(tmp_path: Path) -> None:
    with pytest.raises(InputValidationError):
        load_pdf(tmp_path / "does_not_exist.pdf")

    txt_file = tmp_path / "notes.txt"
    txt_file.write_text("not a pdf", encoding="utf-8")
    with pytest.raises(InputValidationError):
        load_pdf(txt_file)

    empty_pdf = tmp_path / "empty.pdf"
    empty_pdf.write_bytes(b"")
    with pytest.raises(DocumentIngestionError):
        load_pdf(empty_pdf)

    fake_pdf = tmp_path / "fake.pdf"
    fake_pdf.write_bytes(b"NOT_PDF")
    with pytest.raises(DocumentIngestionError):
        load_pdf(fake_pdf)


@pytest.mark.skipif(not SAMPLE_PDF.exists(), reason="Sample Apple PDF not present")
def test_full_ingestion_pipeline_on_sample_pdf() -> None:
    with pytest.raises(FileSizeLimitError):
        load_pdf(SAMPLE_PDF, max_size_bytes=512)

    file_hash = compute_file_hash(SAMPLE_PDF)
    doc_id = f"doc_{file_hash[:16]}"
    raw_pages = load_pdf(SAMPLE_PDF)
    clean_pages = preprocess_documents(raw_pages)
    chunks = chunk_documents(clean_pages)
    enriched = enrich_chunk_metadata(
        chunks,
        source_filename=SAMPLE_PDF.name,
        document_id=doc_id,
        file_hash=file_hash,
    )

    assert len(raw_pages) == 123
    assert len(enriched) > len(raw_pages)
    assert len({c.metadata["chunk_id"] for c in enriched}) == len(enriched)
    assert enriched[0].metadata["company_name"] == "Apple"
    assert enriched[0].metadata["financial_year"] == "2026"
    assert enriched[0].metadata["document_type"] == "annual_report"


def test_infer_metadata_from_filename() -> None:
    inferred = infer_metadata_from_filename("NVIDIA_FY2025_10-K.pdf")
    assert inferred["company_name"] == "NVIDIA"
    assert inferred["financial_year"] == "2025"
    assert inferred["document_type"] == "annual_report"
