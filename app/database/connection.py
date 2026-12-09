"""SQLAlchemy database engine, DeclarativeBase, and session lifecycle management."""

from collections.abc import Generator
from functools import lru_cache
from pathlib import Path

from sqlalchemy import Engine, create_engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.core.config import BASE_DIR, get_settings
from app.core.logger import get_logger

logger = get_logger(__name__)


class Base(DeclarativeBase):
    """Shared SQLAlchemy ORM declarative base for FinSight database models."""


def normalize_database_url(database_url: str) -> str:
    """Resolve relative SQLite file URLs against BASE_DIR and ensure parent folders exist."""
    if database_url.startswith("sqlite:///./"):
        rel_path = database_url.removeprefix("sqlite:///./")
        abs_path = (BASE_DIR / rel_path).resolve()
        abs_path.parent.mkdir(parents=True, exist_ok=True)
        return f"sqlite:///{abs_path.as_posix()}"

    if database_url.startswith("sqlite:///") and database_url != "sqlite:///:memory:":
        raw_path = database_url.removeprefix("sqlite:///")
        Path(raw_path).parent.mkdir(parents=True, exist_ok=True)

    return database_url


def build_engine(database_url: str | None = None) -> Engine:
    """Create a SQLAlchemy Engine for the given (or configured) database URL."""
    raw_url = database_url or get_settings().database_url
    resolved_url = normalize_database_url(raw_url)

    connect_args: dict[str, object] = {}
    if resolved_url.startswith("sqlite"):
        # Required so FastAPI request threads can safely use SQLite sessions.
        connect_args["check_same_thread"] = False

    return create_engine(resolved_url, connect_args=connect_args, future=True)


@lru_cache(maxsize=1)
def get_engine() -> Engine:
    """Return the cached application-wide SQLAlchemy Engine."""
    return build_engine()


@lru_cache(maxsize=1)
def get_session_factory() -> sessionmaker[Session]:
    """Return the cached sessionmaker bound to the application Engine."""
    return sessionmaker(
        bind=get_engine(),
        autoflush=False,
        autocommit=False,
        expire_on_commit=False,
    )


def get_db() -> Generator[Session, None, None]:
    """FastAPI dependency yielding a database session and closing it after request end."""
    session_factory = get_session_factory()
    db = session_factory()
    try:
        yield db
    finally:
        db.close()


def init_db(target_engine: Engine | None = None) -> None:
    """Create all database tables registered on ``Base.metadata``."""
    # Import models inside init_db so Base subclasses register without circular imports.
    import app.database.models  # noqa: F401

    engine = target_engine or get_engine()
    Base.metadata.create_all(bind=engine)
    logger.info("Database tables initialized.")
