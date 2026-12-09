"""Document chunking using LangChain's RecursiveCharacterTextSplitter."""

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter

from app.core.config import get_settings
from app.core.exceptions import DocumentIngestionError, InputValidationError
from app.core.logger import get_logger

logger = get_logger(__name__)

# Try paragraph boundaries first, then line breaks, sentences, words, and finally characters.
_DEFAULT_SEPARATORS = ["\n\n", "\n", ". ", " ", ""]


def create_text_splitter(
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> RecursiveCharacterTextSplitter:
    """Create a configured RecursiveCharacterTextSplitter instance."""
    settings = get_settings()
    resolved_size = settings.chunk_size if chunk_size is None else chunk_size
    resolved_overlap = settings.chunk_overlap if chunk_overlap is None else chunk_overlap

    if resolved_size <= 0:
        raise InputValidationError(
            f"chunk_size must be positive, got {resolved_size}.",
            details={"chunk_size": resolved_size},
        )
    if resolved_overlap < 0 or resolved_overlap >= resolved_size:
        raise InputValidationError(
            f"chunk_overlap ({resolved_overlap}) must be >= 0 and < chunk_size ({resolved_size}).",
            details={"chunk_size": resolved_size, "chunk_overlap": resolved_overlap},
        )

    return RecursiveCharacterTextSplitter(
        chunk_size=resolved_size,
        chunk_overlap=resolved_overlap,
        length_function=len,
        separators=_DEFAULT_SEPARATORS,
        is_separator_regex=False,
        add_start_index=True,
    )


def chunk_documents(
    documents: list[Document],
    *,
    chunk_size: int | None = None,
    chunk_overlap: int | None = None,
) -> list[Document]:
    """Split preprocessed page Documents into overlapping chunks while keeping page metadata.

    Because ``split_documents`` splits each page ``Document`` independently, chunks never
    cross page boundaries and every chunk inherits its exact ``page_number`` and
    ``source_filename``.
    """
    if not documents:
        raise DocumentIngestionError("Cannot chunk an empty document list.")

    splitter = create_text_splitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
    )
    raw_chunks = splitter.split_documents(documents)

    chunks: list[Document] = []
    for chunk_index, chunk in enumerate(raw_chunks):
        text = chunk.page_content.strip()
        if not text:
            continue

        metadata = dict(chunk.metadata)
        metadata["chunk_index"] = len(chunks)
        chunks.append(Document(page_content=text, metadata=metadata))

    if not chunks:
        raise DocumentIngestionError(
            "Chunking produced zero non-empty chunks.",
            details={"source_filename": documents[0].metadata.get("source_filename")},
        )

    avg_chars = sum(len(c.page_content) for c in chunks) // len(chunks)
    logger.info(
        "Split %d pages into %d chunks (avg %d chars/chunk) for '%s'.",
        len(documents),
        len(chunks),
        avg_chars,
        documents[0].metadata.get("source_filename", "unknown"),
    )
    return chunks
