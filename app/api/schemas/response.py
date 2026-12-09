"""Pydantic response schemas for all FinSight FastAPI endpoints."""

from datetime import datetime

from pydantic import BaseModel, ConfigDict, Field

from app.rag.response import RetrievedContextItem, SourceCitation


class HealthResponse(BaseModel):
    """Response payload for ``GET /health``."""

    status: str = "ok"
    app_name: str
    version: str
    vectorstore_chunks: int = 0
    vectorstore_documents: int = 0
    gemini_configured: bool = False


class DocumentInfo(BaseModel):
    """Metadata and processing status for an ingested financial PDF."""

    model_config = ConfigDict(from_attributes=True)

    document_id: str
    document_name: str
    source_filename: str
    company_name: str
    financial_year: str
    document_type: str
    file_size_bytes: int
    total_pages: int
    total_chunks: int
    status: str
    created_at: datetime


class DocumentUploadResponse(BaseModel):
    """Response payload for ``POST /documents/upload``."""

    message: str
    document: DocumentInfo


class DocumentListResponse(BaseModel):
    """Response payload for ``GET /documents``."""

    total: int
    documents: list[DocumentInfo] = Field(default_factory=list)


class DocumentDeleteResponse(BaseModel):
    """Response payload for ``DELETE /documents/{document_id}``."""

    message: str
    document_id: str
    deleted_vectors: int


class ChatResponse(BaseModel):
    """Response payload for ``POST /chat`` with grounded answer and citations."""

    session_id: str
    question: str
    standalone_query: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    retrieved_contexts: list[RetrievedContextItem] = Field(default_factory=list)
    has_verifiable_citation: bool = False
    citation_warning: str | None = None
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    model_name: str = ""


class ChatHistoryMessage(BaseModel):
    """A single persisted chat turn returned by ``GET /chat/history``."""

    model_config = ConfigDict(from_attributes=True)

    id: int
    session_id: str
    role: str
    content: str
    citations: list[SourceCitation] = Field(default_factory=list)
    created_at: datetime


class ChatHistoryResponse(BaseModel):
    """Response payload for ``GET /chat/history``."""

    session_id: str | None = None
    total: int
    messages: list[ChatHistoryMessage] = Field(default_factory=list)
