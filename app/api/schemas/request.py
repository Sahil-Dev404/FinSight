"""Pydantic request schemas for validating FastAPI inputs."""

from typing import Literal

from pydantic import BaseModel, Field, field_validator

from app.ingestion.metadata import ALLOWED_DOCUMENT_TYPES


def _strip_or_none(value: str | None) -> str | None:
    """Normalize blank optional strings to None."""
    if value is None:
        return None
    cleaned = value.strip()
    return cleaned if cleaned else None


class ChatMessageItem(BaseModel):
    """A single prior conversation turn supplied in a chat request."""

    role: Literal["user", "assistant"]
    content: str = Field(..., min_length=1, max_length=10000)

    @field_validator("content")
    @classmethod
    def _validate_non_empty_content(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("Chat message content cannot be blank.")
        return cleaned


class ChatRequest(BaseModel):
    """Validated JSON request body for ``POST /chat``."""

    question: str = Field(
        ...,
        min_length=1,
        max_length=4000,
        description="Financial research question to answer using uploaded documents.",
    )
    session_id: str | None = Field(
        default=None,
        max_length=128,
        description="Conversation session ID used to store and retrieve chat history.",
    )
    chat_history: list[ChatMessageItem] = Field(
        default_factory=list,
        max_length=20,
        description="Optional inline conversation turns for follow-up context.",
    )
    top_k: int | None = Field(
        default=None,
        ge=1,
        le=20,
        description="Optional override for number of retrieved chunks.",
    )
    company_name: str | None = Field(default=None, max_length=200)
    financial_year: str | None = Field(default=None, max_length=16)
    document_type: str | None = Field(default=None, max_length=64)
    document_id: str | None = Field(default=None, max_length=128)
    document_ids: list[str] | None = Field(default=None, max_length=50)

    @field_validator("question")
    @classmethod
    def _validate_question(cls, value: str) -> str:
        cleaned = value.strip()
        if not cleaned:
            raise ValueError("question cannot be blank.")
        return cleaned

    @field_validator(
        "session_id",
        "company_name",
        "financial_year",
        "document_id",
        mode="before",
    )
    @classmethod
    def _normalize_optional_strings(cls, value: str | None) -> str | None:
        return _strip_or_none(value)

    @field_validator("document_type", mode="before")
    @classmethod
    def _validate_document_type(cls, value: str | None) -> str | None:
        cleaned = _strip_or_none(value)
        if cleaned is None:
            return None
        lowered = cleaned.lower()
        if lowered not in ALLOWED_DOCUMENT_TYPES:
            raise ValueError(
                f"Unsupported document_type '{lowered}'. "
                f"Allowed: {sorted(ALLOWED_DOCUMENT_TYPES)}"
            )
        return lowered


class DocumentUploadMetadata(BaseModel):
    """Optional metadata fields accompanying a PDF upload on ``POST /documents/upload``."""

    document_name: str | None = Field(default=None, max_length=255)
    company_name: str | None = Field(default=None, max_length=200)
    financial_year: str | None = Field(default=None, max_length=16)
    document_type: str | None = Field(default=None, max_length=64)

    @field_validator("document_name", "company_name", "financial_year", mode="before")
    @classmethod
    def _normalize_optional_strings(cls, value: str | None) -> str | None:
        return _strip_or_none(value)

    @field_validator("document_type", mode="before")
    @classmethod
    def _validate_document_type(cls, value: str | None) -> str | None:
        cleaned = _strip_or_none(value)
        if cleaned is None:
            return None
        lowered = cleaned.lower()
        if lowered not in ALLOWED_DOCUMENT_TYPES:
            raise ValueError(
                f"Unsupported document_type '{lowered}'. "
                f"Allowed: {sorted(ALLOWED_DOCUMENT_TYPES)}"
            )
        return lowered
