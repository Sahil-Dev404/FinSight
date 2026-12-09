"""Centralized configuration management for FinSight Phase 1."""

from functools import lru_cache
from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Anchor relative paths to the project root (FinSight/) regardless of CWD.
BASE_DIR = Path(__file__).resolve().parents[2]

ValidLogLevel = Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"]


class Settings(BaseSettings):
    """Typed application settings loaded from environment variables and `.env`."""

    model_config = SettingsConfigDict(
        env_file=BASE_DIR / ".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )

    # Application Metadata
    app_name: str = Field(default="FinSight", description="Application name.")
    app_version: str = Field(default="0.1.0", description="Phase 1 semantic version.")

    # Google Gemini LLM Configuration
    gemini_api_key: SecretStr = Field(
        default=SecretStr(""),
        description="Google Gemini API key (masked in logs/repr via SecretStr).",
    )
    gemini_model: str = Field(
        default="gemini-3.5-flash-lite",
        description="Gemini chat model identifier used by LangChain.",
    )
    llm_temperature: float = Field(
        default=0.1,
        ge=0.0,
        le=2.0,
        description="Low temperature keeps financial answers factual and consistent.",
    )

    # Hugging Face Embedding Configuration
    embedding_model: str = Field(
        default="sentence-transformers/all-MiniLM-L6-v2",
        description="Hugging Face Sentence Transformers model name.",
    )

    # Document Chunking Configuration
    chunk_size: int = Field(
        default=1000,
        gt=0,
        description="Maximum character length of each text chunk.",
    )
    chunk_overlap: int = Field(
        default=200,
        ge=0,
        description="Character overlap between consecutive chunks to preserve context.",
    )

    # Vector Database (ChromaDB) Configuration
    chroma_persist_dir: str = Field(
        default="data/chroma_db",
        description="Directory where ChromaDB persists vector embeddings.",
    )
    chroma_collection_name: str = Field(
        default="finsight_documents",
        description="ChromaDB collection name for financial document chunks.",
    )
    retriever_top_k: int = Field(
        default=5,
        ge=1,
        le=50,
        description="Default number of top chunks retrieved per query.",
    )

    # Storage & Database Configuration
    raw_data_dir: str = Field(
        default="data/raw",
        description="Directory storing uploaded raw PDF files.",
    )
    processed_data_dir: str = Field(
        default="data/processed",
        description="Directory storing intermediate processed outputs.",
    )
    database_url: str = Field(
        default="sqlite:///./data/finsight.db",
        description="SQLAlchemy database URL for document and chat metadata.",
    )
    max_upload_size_mb: int = Field(
        default=50,
        ge=1,
        le=500,
        description="Maximum permitted PDF upload size in megabytes.",
    )

    # FastAPI & Frontend Configuration
    api_host: str = Field(default="127.0.0.1", description="FastAPI bind host.")
    api_port: int = Field(default=8000, ge=1, le=65535, description="FastAPI bind port.")
    api_base_url: str = Field(
        default="http://127.0.0.1:8000",
        description="Base URL used by the Streamlit frontend to reach FastAPI.",
    )
    log_level: ValidLogLevel = Field(
        default="INFO",
        description="Application logging verbosity.",
    )

    @field_validator("log_level", mode="before")
    @classmethod
    def _normalize_log_level(cls, value: str) -> str:
        """Normalize log level input so lowercase values like 'info' are accepted."""
        if isinstance(value, str):
            return value.strip().upper()
        return value

    @model_validator(mode="after")
    def _validate_chunk_settings(self) -> "Settings":
        """Ensure overlap is strictly smaller than chunk size."""
        if self.chunk_overlap >= self.chunk_size:
            raise ValueError(
                f"chunk_overlap ({self.chunk_overlap}) must be less than "
                f"chunk_size ({self.chunk_size})."
            )
        return self

    def _resolve_path(self, raw_path: str) -> Path:
        """Resolve relative paths against project root BASE_DIR."""
        path = Path(raw_path)
        return path if path.is_absolute() else (BASE_DIR / path).resolve()

    @property
    def raw_data_path(self) -> Path:
        """Absolute path to the raw PDFs directory."""
        return self._resolve_path(self.raw_data_dir)

    @property
    def processed_data_path(self) -> Path:
        """Absolute path to the processed data directory."""
        return self._resolve_path(self.processed_data_dir)

    @property
    def chroma_persist_path(self) -> Path:
        """Absolute path to the persistent ChromaDB directory."""
        return self._resolve_path(self.chroma_persist_dir)

    @property
    def max_upload_size_bytes(self) -> int:
        """Maximum allowed upload size in bytes."""
        return self.max_upload_size_mb * 1024 * 1024

    def ensure_directories(self) -> None:
        """Create required runtime storage directories if they do not exist."""
        self.raw_data_path.mkdir(parents=True, exist_ok=True)
        self.processed_data_path.mkdir(parents=True, exist_ok=True)
        self.chroma_persist_path.mkdir(parents=True, exist_ok=True)

    def require_gemini_api_key(self) -> str:
        """Return the Gemini API key or raise a clear error if missing/placeholder."""
        key = self.gemini_api_key.get_secret_value().strip()
        if not key or key == "your_gemini_api_key_here":
            raise ValueError(
                "GEMINI_API_KEY is not configured. Set a valid key in your .env file."
            )
        return key


@lru_cache(maxsize=1)
def get_settings() -> Settings:
    """Return a cached Settings instance so `.env` is parsed only once."""
    return Settings()
