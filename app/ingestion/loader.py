"""PDF document validation and page-level text extraction using PyPDF."""

from pathlib import Path

from langchain_core.documents import Document
from pypdf import PdfReader
from pypdf.errors import PdfReadError

from app.core.config import get_settings
from app.core.exceptions import (
    DocumentIngestionError,
    FileSizeLimitError,
    InputValidationError,
)
from app.core.logger import get_logger

logger = get_logger(__name__)

_PDF_MAGIC_HEADER = b"%PDF-"


def validate_pdf_file(
    file_path: str | Path,
    *,
    max_size_bytes: int | None = None,
) -> Path:
    """Validate that the given path points to a non-empty, size-compliant PDF file."""
    path = Path(file_path)

    if not path.exists() or not path.is_file():
        raise InputValidationError(
            f"PDF file does not exist: {path.name}",
            details={"path": str(path)},
        )

    if path.suffix.lower() != ".pdf":
        raise InputValidationError(
            f"Unsupported file type '{path.suffix}'. Only PDF files are supported.",
            details={"filename": path.name, "extension": path.suffix},
        )

    size_bytes = path.stat().st_size
    if size_bytes == 0:
        raise DocumentIngestionError(
            f"Uploaded PDF '{path.name}' is empty (0 bytes).",
            details={"filename": path.name},
        )

    size_limit = max_size_bytes or get_settings().max_upload_size_bytes
    if size_bytes > size_limit:
        limit_mb = size_limit / (1024 * 1024)
        raise FileSizeLimitError(
            f"File '{path.name}' exceeds the {limit_mb:.1f} MB upload limit.",
            details={"filename": path.name, "size_bytes": size_bytes, "limit_bytes": size_limit},
        )

    # Verify PDF magic bytes so renamed non-PDF files are rejected safely.
    with path.open("rb") as f:
        header = f.read(len(_PDF_MAGIC_HEADER))
    if header != _PDF_MAGIC_HEADER:
        raise DocumentIngestionError(
            f"File '{path.name}' does not have a valid PDF header.",
            details={"filename": path.name},
        )

    return path


def load_pdf(
    file_path: str | Path,
    *,
    source_filename: str | None = None,
    max_size_bytes: int | None = None,
) -> list[Document]:
    """Extract text page-by-page from a PDF into LangChain Document objects.

    Each returned ``Document`` preserves its 1-based ``page_number`` and original
    ``source_filename`` in ``metadata`` so downstream chunking and citations
    remain traceable to exact PDF pages.
    """
    validated_path = validate_pdf_file(file_path, max_size_bytes=max_size_bytes)
    original_name = source_filename or validated_path.name

    try:
        reader = PdfReader(str(validated_path))
    except PdfReadError as exc:
        raise DocumentIngestionError(
            f"Failed to parse PDF '{original_name}': malformed or corrupted file.",
            details={"filename": original_name},
        ) from exc
    except Exception as exc:
        raise DocumentIngestionError(
            f"Unexpected error opening PDF '{original_name}'.",
            details={"filename": original_name},
        ) from exc

    if reader.is_encrypted:
        raise DocumentIngestionError(
            f"PDF '{original_name}' is encrypted/password-protected and cannot be read.",
            details={"filename": original_name},
        )

    total_pages = len(reader.pages)
    if total_pages == 0:
        raise DocumentIngestionError(
            f"PDF '{original_name}' contains 0 pages.",
            details={"filename": original_name},
        )

    documents: list[Document] = []
    for page_number, page in enumerate(reader.pages, start=1):
        try:
            text = page.extract_text() or ""
        except Exception as exc:
            logger.warning(
                "Skipping unreadable page %d in '%s': %s",
                page_number,
                original_name,
                exc,
            )
            continue

        if not text.strip():
            logger.debug("Page %d of '%s' has no extractable text; skipping.", page_number, original_name)
            continue

        documents.append(
            Document(
                page_content=text,
                metadata={
                    "source_filename": original_name,
                    "source_path": str(validated_path),
                    "page_number": page_number,
                    "total_pages": total_pages,
                },
            )
        )

    if not documents:
        raise DocumentIngestionError(
            f"No extractable text found in '{original_name}'. "
            "It may be a scanned or image-only PDF.",
            details={"filename": original_name, "total_pages": total_pages},
        )

    logger.info(
        "Loaded %d non-empty pages (out of %d total) from '%s'.",
        len(documents),
        total_pages,
        original_name,
    )
    return documents
