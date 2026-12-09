"""Pytest suite for Stage 3 embeddings, ChromaDB persistence, and retrieval."""

import gc
from pathlib import Path

import pytest
from langchain_core.documents import Document

from app.core.exceptions import InputValidationError
from app.embeddings.embedding_model import embed_query, embed_texts, get_embedding_model
from app.vectorstore.retriever import build_metadata_filter, retrieve_relevant_chunks
from app.vectorstore.vector_db import (
    add_document_chunks,
    delete_document_chunks,
    get_collection_stats,
    get_vector_store,
    has_document,
)


def _sample_chunks() -> list[Document]:
    return [
        Document(
            page_content="Apple total net sales in 2026 were $478,834 million and effective tax rate was 17.0%.",
            metadata={
                "document_id": "doc_apple_2026",
                "document_name": "Apple 2026 10-K",
                "company_name": "Apple",
                "financial_year": "2026",
                "document_type": "annual_report",
                "page_number": 31,
                "total_pages": 123,
                "chunk_index": 0,
                "chunk_id": "doc_apple_2026_chunk_0000",
                "source_filename": "apple_2026_annual_report.pdf",
                "file_hash": "hash_apple",
            },
        ),
        Document(
            page_content="NVIDIA FY2025 revenue grew to $130.5 billion led by Data Center GPU demand.",
            metadata={
                "document_id": "doc_nvidia_2025",
                "document_name": "NVIDIA FY2025 Annual Report",
                "company_name": "NVIDIA",
                "financial_year": "2025",
                "document_type": "annual_report",
                "page_number": 42,
                "total_pages": 100,
                "chunk_index": 0,
                "chunk_id": "doc_nvidia_2025_chunk_0000",
                "source_filename": "nvidia_2025.pdf",
                "file_hash": "hash_nvidia",
            },
        ),
    ]


def test_embedding_validation_and_similarity() -> None:
    with pytest.raises(InputValidationError):
        embed_texts([])
    with pytest.raises(InputValidationError):
        embed_query("   ")

    assert get_embedding_model() is get_embedding_model()
    vecs = embed_texts(["Apple effective tax rate 17.0%", "Retail store locations"])
    q = embed_query("What was Apple's tax rate?")
    assert len(vecs[0]) == len(q) == 384


def test_build_metadata_filter() -> None:
    assert build_metadata_filter() is None
    assert build_metadata_filter(company_name="Apple") == {"company_name": "Apple"}
    assert build_metadata_filter(company_name="Apple", financial_year="2026") == {
        "$and": [{"company_name": "Apple"}, {"financial_year": "2026"}]
    }


def test_chroma_persistence_filtering_and_deletion(tmp_path: Path) -> None:
    chroma_dir = tmp_path / "chroma"
    store = get_vector_store(persist_directory=chroma_dir, collection_name="pytest_col")
    chunks = _sample_chunks()

    add_document_chunks(chunks, vector_store=store)
    # Re-adding identical chunk IDs must not create duplicate records.
    add_document_chunks(chunks, vector_store=store)
    stats = get_collection_stats(vector_store=store)
    assert stats["total_chunks"] == 2
    assert stats["total_documents"] == 2

    hits = retrieve_relevant_chunks(
        "What drove NVIDIA revenue?",
        top_k=2,
        company_name="NVIDIA",
        vector_store=store,
    )
    assert len(hits) == 1
    assert hits[0].metadata["company_name"] == "NVIDIA"
    assert hits[0].metadata["page_number"] == 42

    deleted = delete_document_chunks("doc_apple_2026", vector_store=store)
    assert deleted == 1
    assert has_document("doc_apple_2026", vector_store=store) is False
    assert has_document("doc_nvidia_2025", vector_store=store) is True

    del store
    gc.collect()
