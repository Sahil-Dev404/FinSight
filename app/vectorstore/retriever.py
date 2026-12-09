"""Semantic retrieval and metadata filtering over the persistent ChromaDB store."""

import time
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.vectorstores import VectorStoreRetriever

from app.core.config import get_settings
from app.core.exceptions import InputValidationError, VectorStoreError
from app.core.logger import get_logger
from app.vectorstore.vector_db import get_vector_store

logger = get_logger(__name__)


def build_metadata_filter(
    *,
    company_name: str | None = None,
    financial_year: str | int | None = None,
    document_type: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB-compatible ``where`` filter from optional metadata criteria.

    ChromaDB accepts a single field dictionary when one condition is active, and
    requires an explicit ``{"$and": [...]}`` wrapper when combining two or more.
    """
    clauses: list[dict[str, Any]] = []

    if company_name and company_name.strip():
        clauses.append({"company_name": company_name.strip()})

    if financial_year is not None and str(financial_year).strip():
        clauses.append({"financial_year": str(financial_year).strip()})

    if document_type and document_type.strip():
        clauses.append({"document_type": document_type.strip().lower()})

    if document_id and document_id.strip():
        clauses.append({"document_id": document_id.strip()})
    elif document_ids:
        cleaned_ids = [doc_id.strip() for doc_id in document_ids if doc_id and doc_id.strip()]
        if len(cleaned_ids) == 1:
            clauses.append({"document_id": cleaned_ids[0]})
        elif len(cleaned_ids) > 1:
            clauses.append({"document_id": {"$in": cleaned_ids}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


def get_retriever(
    *,
    top_k: int | None = None,
    company_name: str | None = None,
    financial_year: str | int | None = None,
    document_type: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    vector_store: Chroma | None = None,
) -> VectorStoreRetriever:
    """Return a LangChain ``VectorStoreRetriever`` configured with optional filters."""
    settings = get_settings()
    resolved_k = settings.retriever_top_k if top_k is None else top_k
    if resolved_k < 1:
        raise InputValidationError(f"top_k must be >= 1, got {resolved_k}.")

    metadata_filter = build_metadata_filter(
        company_name=company_name,
        financial_year=financial_year,
        document_type=document_type,
        document_id=document_id,
        document_ids=document_ids,
    )

    search_kwargs: dict[str, Any] = {"k": resolved_k}
    if metadata_filter is not None:
        search_kwargs["filter"] = metadata_filter

    store = vector_store or get_vector_store()
    return store.as_retriever(search_type="similarity", search_kwargs=search_kwargs)


def retrieve_relevant_chunks(
    query: str,
    *,
    top_k: int | None = None,
    company_name: str | None = None,
    financial_year: str | int | None = None,
    document_type: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    vector_store: Chroma | None = None,
) -> list[Document]:
    """Retrieve top-K semantically relevant chunks with relevance scores and latency logging."""
    cleaned_query = (query or "").strip()
    if not cleaned_query:
        raise InputValidationError("Search query cannot be empty.")

    settings = get_settings()
    resolved_k = settings.retriever_top_k if top_k is None else top_k
    if resolved_k < 1:
        raise InputValidationError(f"top_k must be >= 1, got {resolved_k}.")

    metadata_filter = build_metadata_filter(
        company_name=company_name,
        financial_year=financial_year,
        document_type=document_type,
        document_id=document_id,
        document_ids=document_ids,
    )

    store = vector_store or get_vector_store()
    start_time = time.perf_counter()

    try:
        search_kwargs: dict[str, Any] = {}
        if metadata_filter is not None:
            search_kwargs["filter"] = metadata_filter
        results = store.similarity_search_with_relevance_scores(
            cleaned_query,
            k=resolved_k,
            **search_kwargs,
        )
    except Exception as exc:
        raise VectorStoreError(
            "Semantic retrieval from ChromaDB failed.",
            details={"query": cleaned_query[:100]},
        ) from exc

    elapsed_ms = (time.perf_counter() - start_time) * 1000.0
    retrieved_docs: list[Document] = []
    for doc, score in results:
        metadata = dict(doc.metadata)
        metadata["similarity_score"] = round(float(score), 4)
        retrieved_docs.append(Document(page_content=doc.page_content, metadata=metadata))

    logger.info(
        "Retrieved %d chunks in %.1f ms (top_k=%d, filter=%s).",
        len(retrieved_docs),
        elapsed_ms,
        resolved_k,
        metadata_filter,
    )
    return retrieved_docs
