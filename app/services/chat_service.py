"""Business logic for conversational RAG question answering and chat history."""

import json
from uuid import uuid4

from langchain_chroma import Chroma
from langchain_core.language_models.chat_models import BaseChatModel
from sqlalchemy import delete, select
from sqlalchemy.orm import Session

from app.api.schemas.request import ChatRequest
from app.api.schemas.response import ChatResponse
from app.core.exceptions import InputValidationError
from app.core.logger import get_logger
from app.database.models import ChatMessageRecord
from app.rag.chain import run_rag_pipeline
from app.rag.response import build_rag_response

logger = get_logger(__name__)

_DEFAULT_HISTORY_CONTEXT_LIMIT = 10


def _load_recent_session_history(
    db: Session,
    session_id: str,
    *,
    limit: int = _DEFAULT_HISTORY_CONTEXT_LIMIT,
) -> list[dict[str, str]]:
    """Fetch the most recent conversation turns for a session in chronological order."""
    stmt = (
        select(ChatMessageRecord)
        .where(ChatMessageRecord.session_id == session_id)
        .order_by(ChatMessageRecord.id.desc())
        .limit(limit)
    )
    rows = list(reversed(list(db.scalars(stmt).all())))
    return [{"role": row.role, "content": row.content} for row in rows]


def answer_question(
    db: Session,
    request: ChatRequest,
    *,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
) -> ChatResponse:
    """Execute the RAG pipeline for a chat request and persist the conversation turn."""
    session_id = request.session_id or f"sess_{uuid4().hex[:12]}"

    # Use explicit request chat_history if supplied; otherwise load stored session turns.
    if request.chat_history:
        history_payload: list[dict[str, str]] = [
            {"role": item.role, "content": item.content}
            for item in request.chat_history
        ]
    elif request.session_id:
        history_payload = _load_recent_session_history(db, session_id)
    else:
        history_payload = []

    raw_result = run_rag_pipeline(
        request.question,
        chat_history=history_payload,
        top_k=request.top_k,
        company_name=request.company_name,
        financial_year=request.financial_year,
        document_type=request.document_type,
        document_id=request.document_id,
        document_ids=request.document_ids,
        vector_store=vector_store,
        llm=llm,
    )
    rag_response = build_rag_response(raw_result)

    citations_json = json.dumps([c.model_dump() for c in rag_response.citations])
    user_record = ChatMessageRecord(
        session_id=session_id,
        role="user",
        content=rag_response.question,
        citations_json="[]",
    )
    assistant_record = ChatMessageRecord(
        session_id=session_id,
        role="assistant",
        content=rag_response.answer,
        citations_json=citations_json,
    )
    db.add_all([user_record, assistant_record])
    db.commit()

    logger.info(
        "Persisted chat turn for session_id=%s (citations=%d, total_ms=%.1f).",
        session_id,
        len(rag_response.citations),
        rag_response.total_latency_ms,
    )

    return ChatResponse(
        session_id=session_id,
        question=rag_response.question,
        standalone_query=rag_response.standalone_query,
        answer=rag_response.answer,
        citations=rag_response.citations,
        retrieved_contexts=rag_response.retrieved_contexts,
        has_verifiable_citation=rag_response.has_verifiable_citation,
        citation_warning=rag_response.citation_warning,
        retrieval_latency_ms=rag_response.retrieval_latency_ms,
        total_latency_ms=rag_response.total_latency_ms,
        model_name=rag_response.model_name,
    )


def get_chat_history(
    db: Session,
    *,
    session_id: str | None = None,
    limit: int = 50,
) -> list[ChatMessageRecord]:
    """Retrieve persisted chat messages ordered chronologically."""
    if limit < 1:
        raise InputValidationError(f"limit must be >= 1, got {limit}.")

    stmt = select(ChatMessageRecord)
    if session_id and session_id.strip():
        stmt = stmt.where(ChatMessageRecord.session_id == session_id.strip())

    stmt = stmt.order_by(ChatMessageRecord.id.desc()).limit(limit)
    rows = list(db.scalars(stmt).all())
    rows.reverse()
    return rows


def clear_chat_history(
    db: Session,
    *,
    session_id: str | None = None,
) -> int:
    """Delete persisted chat messages for a session (or all sessions) and return count."""
    stmt = delete(ChatMessageRecord)
    if session_id and session_id.strip():
        stmt = stmt.where(ChatMessageRecord.session_id == session_id.strip())

    result = db.execute(stmt)
    db.commit()
    deleted_count = int(result.rowcount or 0)
    logger.info("Cleared %d chat messages (session_id=%s).", deleted_count, session_id or "ALL")
    return deleted_count
