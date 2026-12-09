"""Non-destructive text preprocessing for extracted financial PDF pages."""

import re
import unicodedata

from langchain_core.documents import Document

from app.core.exceptions import DocumentIngestionError
from app.core.logger import get_logger

logger = get_logger(__name__)

# Invisible Unicode/extraction artefacts that carry no financial meaning.
_CONTROL_ARTIFACTS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\u200b-\u200d\ufeff\xad]")
_HORIZONTAL_SPACES_RE = re.compile(r"[ \t\xa0]+")
_EXCESS_NEWLINES_RE = re.compile(r"\n{3,}")


def clean_text(text: str) -> str:
    """Clean PyPDF extraction noise while preserving financial figures and structure.

    Performs safe normalization:
    - Applies Unicode NFKC normalization (e.g. converts ligatures like ``ﬁ`` -> ``fi``).
    - Removes invisible control characters and soft hyphens.
    - Normalizes line endings (``\\r\\n`` / ``\\r`` -> ``\\n``).
    - Collapses repeated spaces/tabs/non-breaking spaces per line.
    - Preserves single line breaks (important for financial tables) and collapses 3+
      consecutive blank lines into a single paragraph break (``\\n\\n``).

    Numbers, currency symbols, percentages, negative parentheses, and dates remain intact.
    """
    if not text:
        return ""

    normalized = unicodedata.normalize("NFKC", text)
    normalized = _CONTROL_ARTIFACTS_RE.sub("", normalized)
    normalized = normalized.replace("\r\n", "\n").replace("\r", "\n")

    cleaned_lines = [
        _HORIZONTAL_SPACES_RE.sub(" ", line).strip()
        for line in normalized.split("\n")
    ]
    joined = "\n".join(cleaned_lines)
    joined = _EXCESS_NEWLINES_RE.sub("\n\n", joined)
    return joined.strip()


def preprocess_documents(documents: list[Document]) -> list[Document]:
    """Clean ``page_content`` for each page Document while preserving page boundaries.

    Args:
        documents: Page-level LangChain ``Document`` objects produced by ``load_pdf``.

    Returns:
        New ``Document`` objects with cleaned text and original metadata intact.
    """
    if not documents:
        raise DocumentIngestionError("Cannot preprocess an empty document list.")

    processed: list[Document] = []
    for doc in documents:
        cleaned_content = clean_text(doc.page_content)
        if not cleaned_content:
            logger.debug(
                "Dropping page %s of '%s' because it became empty after cleaning.",
                doc.metadata.get("page_number"),
                doc.metadata.get("source_filename"),
            )
            continue

        processed.append(
            Document(
                page_content=cleaned_content,
                metadata=dict(doc.metadata),
            )
        )

    if not processed:
        raise DocumentIngestionError(
            "All pages became empty after preprocessing.",
            details={"source_filename": documents[0].metadata.get("source_filename")},
        )

    logger.info(
        "Preprocessed %d/%d pages from '%s'.",
        len(processed),
        len(documents),
        processed[0].metadata.get("source_filename", "unknown"),
    )
    return processed
