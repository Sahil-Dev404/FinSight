"""Modular Hugging Face embedding model loader and helpers."""

from functools import lru_cache

from langchain_core.embeddings import Embeddings
from langchain_huggingface import HuggingFaceEmbeddings

from app.core.config import get_settings
from app.core.exceptions import EmbeddingError, InputValidationError
from app.core.logger import get_logger

logger = get_logger(__name__)


@lru_cache(maxsize=2)
def _load_huggingface_embeddings(
    model_name: str,
    normalize_embeddings: bool = True,
) -> HuggingFaceEmbeddings:
    """Load and cache a Hugging Face Sentence Transformers embedding model."""
    logger.info("Loading embedding model '%s'...", model_name)
    try:
        model = HuggingFaceEmbeddings(
            model_name=model_name,
            encode_kwargs={"normalize_embeddings": normalize_embeddings},
            query_encode_kwargs={"normalize_embeddings": normalize_embeddings},
        )
    except Exception as exc:
        raise EmbeddingError(
            f"Failed to load embedding model '{model_name}'.",
            details={"model_name": model_name},
        ) from exc

    logger.info("Embedding model '%s' loaded successfully.", model_name)
    return model


def get_embedding_model(
    model_name: str | None = None,
    *,
    normalize_embeddings: bool = True,
) -> Embeddings:
    """Return a cached LangChain ``Embeddings`` interface for documents and queries.

    Returning the abstract ``Embeddings`` base class keeps vectorstore and retrieval
    modules decoupled from the underlying provider so models can be swapped cleanly.
    """
    resolved_model = (model_name or get_settings().embedding_model).strip()
    if not resolved_model:
        raise InputValidationError("Embedding model name cannot be empty.")
    return _load_huggingface_embeddings(resolved_model, normalize_embeddings)


def embed_texts(
    texts: list[str],
    *,
    model_name: str | None = None,
) -> list[list[float]]:
    """Generate dense embedding vectors for a list of document chunks."""
    if not texts:
        raise InputValidationError("Cannot generate embeddings for an empty text list.")

    cleaned = [t.strip() for t in texts]
    if any(not t for t in cleaned):
        raise InputValidationError("All texts passed to embed_texts must be non-empty.")

    model = get_embedding_model(model_name=model_name)
    try:
        vectors = model.embed_documents(cleaned)
    except Exception as exc:
        raise EmbeddingError(
            "Failed to generate document embeddings.",
            details={"num_texts": len(cleaned)},
        ) from exc

    logger.debug("Generated %d document embeddings (dim=%d).", len(vectors), len(vectors[0]))
    return vectors


def embed_query(
    query: str,
    *,
    model_name: str | None = None,
) -> list[float]:
    """Generate an embedding vector for a single search query using the same model."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise InputValidationError("Query text cannot be empty when generating embeddings.")

    model = get_embedding_model(model_name=model_name)
    try:
        return model.embed_query(cleaned_query)
    except Exception as exc:
        raise EmbeddingError("Failed to generate query embedding.") from exc
