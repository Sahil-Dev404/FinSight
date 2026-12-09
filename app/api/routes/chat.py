"""FastAPI routes for conversational financial Q&A and chat history."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas.request import ChatRequest
from app.api.schemas.response import (
    ChatHistoryMessage,
    ChatHistoryResponse,
    ChatResponse,
)
from app.database.connection import get_db
from app.services.chat_service import (
    answer_question,
    clear_chat_history,
    get_chat_history,
)

router = APIRouter(prefix="/chat", tags=["Chat"])


@router.post(
    "",
    response_model=ChatResponse,
    summary="Ask a financial question using the RAG pipeline",
)
def chat_route(
    payload: ChatRequest,
    db: Session = Depends(get_db),
) -> ChatResponse:
    """Execute retrieval-augmented generation and return answer with source citations."""
    return answer_question(db, payload)


@router.get(
    "/history",
    response_model=ChatHistoryResponse,
    summary="Retrieve persisted conversation history",
)
def chat_history_route(
    session_id: str | None = Query(default=None, description="Optional session ID filter."),
    limit: int = Query(default=50, ge=1, le=200, description="Maximum messages to return."),
    db: Session = Depends(get_db),
) -> ChatHistoryResponse:
    """Return persisted chat turns ordered chronologically."""
    rows = get_chat_history(db, session_id=session_id, limit=limit)
    messages = [ChatHistoryMessage.model_validate(row) for row in rows]
    return ChatHistoryResponse(
        session_id=session_id,
        total=len(messages),
        messages=messages,
    )


@router.delete(
    "/history",
    summary="Clear persisted conversation history",
)
def clear_chat_history_route(
    session_id: str | None = Query(default=None, description="Session ID to clear (or all if omitted)."),
    db: Session = Depends(get_db),
) -> dict[str, int | str]:
    """Delete persisted chat history for a session (or all sessions)."""
    deleted = clear_chat_history(db, session_id=session_id)
    return {
        "message": "Chat history cleared successfully.",
        "deleted_messages": deleted,
    }
