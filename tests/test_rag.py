"""Pytest suite for Stage 4 RAG pipeline, citations, and Stage 5 FastAPI endpoints."""

import gc
from pathlib import Path

from fastapi.testclient import TestClient
from langchain_core.documents import Document
from langchain_core.language_models.fake_chat_models import FakeListChatModel
from sqlalchemy import create_engine
from sqlalchemy.orm import sessionmaker
from sqlalchemy.pool import StaticPool

from app.api.schemas.request import ChatRequest
from app.database.connection import Base, get_db
from app.main import app
from app.rag.chain import run_rag_pipeline
from app.rag.response import build_rag_response
from app.services.chat_service import answer_question, get_chat_history
from app.vectorstore.vector_db import add_document_chunks, get_vector_store


def _make_test_chunk() -> Document:
    return Document(
        page_content="Apple's total net sales in 2026 were $478,834 million, up 15% from $416,161 million in 2025.",
        metadata={
            "document_id": "doc_apple_test",
            "document_name": "Apple 2026 10-K",
            "company_name": "Apple",
            "financial_year": "2026",
            "document_type": "annual_report",
            "page_number": 29,
            "total_pages": 123,
            "chunk_index": 0,
            "chunk_id": "doc_apple_test_chunk_0000",
            "source_filename": "apple_2026_annual_report.pdf",
            "file_hash": "test_hash",
        },
    )


def test_rag_pipeline_and_citations(tmp_path: Path) -> None:
    store = get_vector_store(persist_directory=tmp_path / "chroma", collection_name="pytest_rag")
    add_document_chunks([_make_test_chunk()], vector_store=store)

    llm = FakeListChatModel(
        responses=["Apple's total net sales in 2026 were $478,834 million [Apple 2026 10-K, Page 29]."]
    )
    raw = run_rag_pipeline(
        "What were Apple's total net sales in 2026?",
        top_k=2,
        vector_store=store,
        llm=llm,
    )
    formatted = build_rag_response(raw)
    assert formatted.has_verifiable_citation is True
    assert formatted.citations[0].page_number == 29
    assert "478,834" in formatted.answer

    no_match = run_rag_pipeline(
        "What was Tesla's revenue?",
        company_name="Tesla",
        vector_store=store,
        llm=FakeListChatModel(responses=["unused"]),
    )
    no_match_formatted = build_rag_response(no_match)
    assert no_match_formatted.has_verifiable_citation is False
    assert no_match_formatted.citation_warning is not None

    del store
    gc.collect()


def test_chat_service_persists_turns(tmp_path: Path) -> None:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    store = get_vector_store(persist_directory=tmp_path / "chroma", collection_name="pytest_chat")
    add_document_chunks([_make_test_chunk()], vector_store=store)

    with SessionLocal() as db:
        resp = answer_question(
            db,
            ChatRequest(question="What were Apple net sales in 2026?", session_id="s1"),
            vector_store=store,
            llm=FakeListChatModel(responses=["$478,834 million [Apple 2026 10-K, Page 29]."]),
        )
        assert resp.session_id == "s1"
        assert len(get_chat_history(db, session_id="s1")) == 2

    del store
    gc.collect()


def test_fastapi_health_and_routes() -> None:
    engine = create_engine(
        "sqlite:///:memory:",
        connect_args={"check_same_thread": False},
        poolclass=StaticPool,
    )
    Base.metadata.create_all(bind=engine)
    SessionLocal = sessionmaker(bind=engine, autoflush=False, autocommit=False, expire_on_commit=False)

    def override_get_db():
        db = SessionLocal()
        try:
            yield db
        finally:
            db.close()

    app.dependency_overrides[get_db] = override_get_db
    with TestClient(app) as client:
        assert client.get("/health").status_code == 200
        assert client.get("/documents").status_code == 200
        assert client.get("/chat/history").status_code == 200
    app.dependency_overrides.clear()
