"""FastAPI application entry point for the FinSight Phase 1 backend."""

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import Depends, FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.api.routes.chat import router as chat_router
from app.api.routes.documents import router as documents_router
from app.api.routes.upload import router as upload_router
from app.api.schemas.response import HealthResponse
from app.core.config import get_settings
from app.core.exceptions import FinSightError
from app.core.logger import get_logger, setup_logging
from app.database.connection import get_db, init_db
from app.database.models import DocumentRecord

logger = get_logger(__name__)


@asynccontextmanager
async def lifespan(_app: FastAPI) -> AsyncIterator[None]:
    """Initialize logging, storage directories, and database tables on startup."""
    settings = get_settings()
    setup_logging()
    settings.ensure_directories()
    init_db()
    logger.info(
        "%s v%s backend started (api=%s:%d).",
        settings.app_name,
        settings.app_version,
        settings.api_host,
        settings.api_port,
    )
    yield
    logger.info("%s backend shutting down.", settings.app_name)


def create_app() -> FastAPI:
    """Create and configure the FinSight FastAPI application."""
    settings = get_settings()

    application = FastAPI(
        title=f"{settings.app_name} API",
        version=settings.app_version,
        description="Phase 1 RAG-based Financial Research Assistant API.",
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=[
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
            "http://localhost:8000",
            "http://127.0.0.1:8000",
        ],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    @application.exception_handler(FinSightError)
    async def finsight_exception_handler(
        _request: Request,
        exc: FinSightError,
    ) -> JSONResponse:
        logger.warning("Handled FinSightError (%s): %s", exc.__class__.__name__, exc.message)
        return JSONResponse(status_code=exc.status_code, content=exc.to_dict())

    @application.exception_handler(Exception)
    async def unhandled_exception_handler(
        _request: Request,
        exc: Exception,
    ) -> JSONResponse:
        logger.exception("Unhandled server exception: %s", exc)
        return JSONResponse(
            status_code=500,
            content={
                "error": "InternalServerError",
                "message": "An unexpected internal error occurred.",
            },
        )

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check(db: Session = Depends(get_db)) -> HealthResponse:
        """Report API health, indexed document/chunk counts, and Gemini key status."""
        doc_count = db.scalar(select(func.count()).select_from(DocumentRecord)) or 0
        chunk_count = (
            db.scalar(select(func.coalesce(func.sum(DocumentRecord.total_chunks), 0)))
            or 0
        )
        key_val = settings.gemini_api_key.get_secret_value().strip()
        gemini_configured = bool(key_val and key_val != "your_gemini_api_key_here")

        return HealthResponse(
            status="ok",
            app_name=settings.app_name,
            version=settings.app_version,
            vectorstore_chunks=int(chunk_count),
            vectorstore_documents=int(doc_count),
            gemini_configured=gemini_configured,
        )

    application.include_router(upload_router)
    application.include_router(documents_router)
    application.include_router(chat_router)

    return application


app = create_app()


if __name__ == "__main__":
    import uvicorn

    cfg = get_settings()
    uvicorn.run(
        "app.main:app",
        host=cfg.api_host,
        port=cfg.api_port,
        reload=True,
    )
