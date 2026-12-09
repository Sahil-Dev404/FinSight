"""Persistent ChromaDB vector store management for FinSight."""

from pathlib import Path
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.embeddings import Embeddings

from app.core.config import get_settings
from app.core.exceptions import InputValidationError, VectorStoreError
from app.core.logger import get_logger
from app.embeddings.embedding_model import get_embedding_model

logger = get_logger(__name__)

_DEFAULT_BATCH_SIZE = 100


def get_vector_store(
    *,
    persist_directory: str | Path | None = None,
    collection_name: str | None = None,
    embedding_function: Embeddings | None = None,
) -> Chroma:
    """Open or initialize a persistent local ChromaDB collection.

    Args:
        persist_directory: Optional override path (useful for isolated tests).
        collection_name: Optional Chroma collection name override.
        embedding_function: Optional LangChain ``Embeddings`` implementation.
            Defaults to ``get_embedding_model()``.
    """
    settings = get_settings()
    resolved_dir = (
        Path(persist_directory).resolve()
        if persist_directory is not None
        else settings.chroma_persist_path
    )
    resolved_collection = (collection_name or settings.chroma_collection_name).strip()
    if not resolved_collection:
        raise InputValidationError("Chroma collection name cannot be empty.")

    resolved_dir.mkdir(parents=True, exist_ok=True)
    embeddings = embedding_function or get_embedding_model()

    try:
        return Chroma(
            collection_name=resolved_collection,
            embedding_function=embeddings,
            persist_directory=str(resolved_dir),
            collection_metadata={"hnsw:space": "cosine"},
        )
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to initialize ChromaDB at '{resolved_dir}'.",
            details={"collection_name": resolved_collection},
        ) from exc


def add_document_chunks(
    chunks: list[Document],
    *,
    vector_store: Chroma | None = None,
    batch_size: int = _DEFAULT_BATCH_SIZE,
) -> list[str]:
    """Store document chunks and their embeddings in ChromaDB using deterministic IDs.

    Using each chunk's ``chunk_id`` metadata field prevents duplicate vector records
    if the same chunks are upserted more than once.
    """
    if not chunks:
        raise InputValidationError("Cannot add an empty chunk list to the vector store.")
    if batch_size <= 0:
        raise InputValidationError(f"batch_size must be positive, got {batch_size}.")

    ids: list[str] = []
    for idx, chunk in enumerate(chunks):
        chunk_id = chunk.metadata.get("chunk_id")
        if not chunk_id or not isinstance(chunk_id, str):
            raise InputValidationError(
                f"Chunk at index {idx} is missing a valid string 'chunk_id' in metadata."
            )
        ids.append(chunk_id)

    store = vector_store or get_vector_store()
    stored_ids: list[str] = []

    try:
        for start in range(0, len(chunks), batch_size):
            batch_docs = chunks[start : start + batch_size]
            batch_ids = ids[start : start + batch_size]
            added = store.add_documents(documents=batch_docs, ids=batch_ids)
            stored_ids.extend(added)
    except Exception as exc:
        raise VectorStoreError(
            "Failed to store document chunks in ChromaDB.",
            details={"num_chunks": len(chunks)},
        ) from exc

    doc_id = chunks[0].metadata.get("document_id", "unknown")
    logger.info(
        "Stored %d chunks in ChromaDB for document_id=%s.",
        len(stored_ids),
        doc_id,
    )
    return stored_ids


def has_document(
    document_id: str,
    *,
    vector_store: Chroma | None = None,
) -> bool:
    """Return True if at least one chunk for ``document_id`` exists in ChromaDB."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        raise InputValidationError("document_id cannot be empty.")

    store = vector_store or get_vector_store()
    try:
        result = store.get(where={"document_id": cleaned_id}, limit=1, include=[])
        return bool(result.get("ids"))
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to check existence of document '{cleaned_id}' in ChromaDB.",
            details={"document_id": cleaned_id},
        ) from exc


def delete_document_chunks(
    document_id: str,
    *,
    vector_store: Chroma | None = None,
) -> int:
    """Delete all vector chunks belonging to ``document_id`` from ChromaDB."""
    cleaned_id = (document_id or "").strip()
    if not cleaned_id:
        raise InputValidationError("document_id cannot be empty.")

    store = vector_store or get_vector_store()
    try:
        existing = store.get(where={"document_id": cleaned_id}, include=[])
        existing_ids: list[str] = existing.get("ids") or []
        if not existing_ids:
            logger.info("No vectors found in ChromaDB for document_id=%s.", cleaned_id)
            return 0

        store.delete(ids=existing_ids)
        logger.info(
            "Deleted %d vector chunks from ChromaDB for document_id=%s.",
            len(existing_ids),
            cleaned_id,
        )
        return len(existing_ids)
    except Exception as exc:
        raise VectorStoreError(
            f"Failed to delete chunks for document '{cleaned_id}' from ChromaDB.",
            details={"document_id": cleaned_id},
        ) from exc


def get_collection_stats(
    *,
    vector_store: Chroma | None = None,
) -> dict[str, Any]:
    """Return basic counts of stored chunks and unique document IDs."""
    store = vector_store or get_vector_store()
    try:
        data = store.get(include=["metadatas"])
        ids = data.get("ids") or []
        metadatas = data.get("metadatas") or []
        doc_ids = {
            meta["document_id"]
            for meta in metadatas
            if isinstance(meta, dict) and meta.get("document_id")
        }
        return {
            "total_chunks": len(ids),
            "total_documents": len(doc_ids),
            "document_ids": sorted(doc_ids),
        }
    except Exception as exc:
        raise VectorStoreError("Failed to read ChromaDB collection statistics.") from exc
