"""REST API client used by the Streamlit frontend to communicate with FastAPI."""

import os
from pathlib import Path
from typing import Any

import httpx
from dotenv import load_dotenv

# Load project-root .env so API_BASE_URL is respected without importing backend code.
load_dotenv(Path(__file__).resolve().parents[2] / ".env")


class APIClientError(Exception):
    """Raised when the FastAPI backend returns an error or is unreachable."""

    def __init__(self, message: str, status_code: int | None = None) -> None:
        self.message = message
        self.status_code = status_code
        super().__init__(message)


class FinSightAPIClient:
    """Thin synchronous HTTP client wrapping FinSight's FastAPI endpoints."""

    def __init__(self, base_url: str | None = None, timeout: float = 120.0) -> None:
        raw_url = base_url or os.getenv("API_BASE_URL", "http://127.0.0.1:8000")
        self.base_url = raw_url.rstrip("/")
        self.timeout = timeout

    def _request(self, method: str, path: str, **kwargs: Any) -> dict[str, Any]:
        url = f"{self.base_url}{path}"
        try:
            with httpx.Client(timeout=self.timeout) as client:
                response = client.request(method, url, **kwargs)
        except httpx.ConnectError as exc:
            raise APIClientError(
                f"Cannot connect to FinSight backend at {self.base_url}. "
                "Ensure the FastAPI server is running."
            ) from exc
        except httpx.TimeoutException as exc:
            raise APIClientError(
                "Request to FinSight backend timed out. Try again or check server logs."
            ) from exc
        except httpx.HTTPError as exc:
            raise APIClientError(f"HTTP communication error: {exc}") from exc

        if response.status_code >= 400:
            detail = self._extract_error_message(response)
            raise APIClientError(detail, status_code=response.status_code)

        return response.json()

    @staticmethod
    def _extract_error_message(response: httpx.Response) -> str:
        try:
            payload = response.json()
        except ValueError:
            return response.text or f"Backend returned HTTP {response.status_code}."

        if isinstance(payload, dict):
            if "message" in payload:
                return str(payload["message"])
            if "detail" in payload:
                return str(payload["detail"])
        return f"Backend returned HTTP {response.status_code}."

    def check_health(self) -> dict[str, Any]:
        """Call ``GET /health``."""
        return self._request("GET", "/health")

    def list_documents(
        self,
        *,
        company_name: str | None = None,
        financial_year: str | None = None,
        document_type: str | None = None,
    ) -> dict[str, Any]:
        """Call ``GET /documents`` with optional metadata filters."""
        params: dict[str, str] = {}
        if company_name:
            params["company_name"] = company_name
        if financial_year:
            params["financial_year"] = financial_year
        if document_type:
            params["document_type"] = document_type
        return self._request("GET", "/documents", params=params)

    def get_document(self, document_id: str) -> dict[str, Any]:
        """Call ``GET /documents/{document_id}``."""
        return self._request("GET", f"/documents/{document_id}")

    def upload_document(
        self,
        *,
        filename: str,
        file_bytes: bytes,
        document_name: str | None = None,
        company_name: str | None = None,
        financial_year: str | None = None,
        document_type: str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /documents/upload`` using multipart form data."""
        data: dict[str, str] = {}
        if document_name and document_name.strip():
            data["document_name"] = document_name.strip()
        if company_name and company_name.strip():
            data["company_name"] = company_name.strip()
        if financial_year and financial_year.strip():
            data["financial_year"] = financial_year.strip()
        if document_type and document_type.strip():
            data["document_type"] = document_type.strip()

        files = {"file": (filename, file_bytes, "application/pdf")}
        return self._request("POST", "/documents/upload", files=files, data=data)

    def delete_document(self, document_id: str) -> dict[str, Any]:
        """Call ``DELETE /documents/{document_id}``."""
        return self._request("DELETE", f"/documents/{document_id}")

    def send_chat_message(
        self,
        *,
        question: str,
        session_id: str | None = None,
        chat_history: list[dict[str, str]] | None = None,
        top_k: int | None = None,
        company_name: str | None = None,
        financial_year: str | None = None,
        document_type: str | None = None,
        document_id: str | None = None,
    ) -> dict[str, Any]:
        """Call ``POST /chat``."""
        payload: dict[str, Any] = {"question": question}
        if session_id:
            payload["session_id"] = session_id
        if chat_history:
            payload["chat_history"] = chat_history
        if top_k is not None:
            payload["top_k"] = top_k
        if company_name:
            payload["company_name"] = company_name
        if financial_year:
            payload["financial_year"] = financial_year
        if document_type:
            payload["document_type"] = document_type
        if document_id:
            payload["document_id"] = document_id

        return self._request("POST", "/chat", json=payload)

    def get_chat_history(
        self,
        *,
        session_id: str | None = None,
        limit: int = 50,
    ) -> dict[str, Any]:
        """Call ``GET /chat/history``."""
        params: dict[str, Any] = {"limit": limit}
        if session_id:
            params["session_id"] = session_id
        return self._request("GET", "/chat/history", params=params)

    def clear_chat_history(self, *, session_id: str | None = None) -> dict[str, Any]:
        """Call ``DELETE /chat/history``."""
        params: dict[str, str] = {}
        if session_id:
            params["session_id"] = session_id
        return self._request("DELETE", "/chat/history", params=params)
