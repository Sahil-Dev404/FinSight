"""Custom domain exceptions for FinSight Phase 1."""

from typing import Any


class FinSightError(Exception):
    """Base exception for all FinSight domain and pipeline errors."""

    default_status_code: int = 500
    default_message: str = "An unexpected FinSight error occurred."

    def __init__(
        self,
        message: str | None = None,
        *,
        status_code: int | None = None,
        details: dict[str, Any] | None = None,
    ) -> None:
        self.message = message or self.default_message
        self.status_code = status_code if status_code is not None else self.default_status_code
        self.details = details or {}
        super().__init__(self.message)

    def to_dict(self) -> dict[str, Any]:
        """Serialize the exception into a safe, API-friendly payload."""
        payload: dict[str, Any] = {
            "error": self.__class__.__name__,
            "message": self.message,
        }
        if self.details:
            payload["details"] = self.details
        return payload


class ConfigurationError(FinSightError):
    """Raised when required configuration or API credentials are missing/invalid."""

    default_status_code = 500
    default_message = "Application configuration is invalid or incomplete."


class InputValidationError(FinSightError):
    """Raised when user input or uploaded file metadata fails validation."""

    default_status_code = 400
    default_message = "Invalid input provided."


class FileSizeLimitError(FinSightError):
    """Raised when an uploaded PDF exceeds the configured maximum size."""

    default_status_code = 413
    default_message = "Uploaded file exceeds the maximum allowed size."


class DocumentNotFoundError(FinSightError):
    """Raised when a requested document ID does not exist."""

    default_status_code = 404
    default_message = "Requested document was not found."


class DuplicateDocumentError(FinSightError):
    """Raised when attempting to ingest a document that already exists."""

    default_status_code = 409
    default_message = "This document has already been ingested."


class DocumentIngestionError(FinSightError):
    """Raised when a PDF cannot be parsed, is empty, or fails preprocessing/chunking."""

    default_status_code = 422
    default_message = "Failed to extract or process the uploaded PDF document."


class EmbeddingError(FinSightError):
    """Raised when the embedding model fails to load or encode text."""

    default_status_code = 500
    default_message = "Failed to generate text embeddings."


class VectorStoreError(FinSightError):
    """Raised when ChromaDB storage, retrieval, or deletion fails."""

    default_status_code = 500
    default_message = "Vector database operation failed."


class LLMServiceError(FinSightError):
    """Raised when the Gemini API fails, times out, or hits rate limits."""

    default_status_code = 502
    default_message = "LLM service failed to generate a response."
