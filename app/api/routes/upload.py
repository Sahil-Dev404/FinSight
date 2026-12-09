"""FastAPI route for uploading and ingesting financial PDF documents."""

from fastapi import APIRouter, Depends, File, Form, UploadFile, status
from pydantic import ValidationError as PydanticValidationError
from sqlalchemy.orm import Session

from app.api.schemas.request import DocumentUploadMetadata
from app.api.schemas.response import DocumentInfo, DocumentUploadResponse
from app.core.exceptions import InputValidationError
from app.database.connection import get_db
from app.services.document_service import ingest_uploaded_pdf

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.post(
    "/upload",
    response_model=DocumentUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and ingest a financial PDF document",
)
async def upload_document(
    file: UploadFile = File(..., description="Financial PDF file to upload and ingest."),
    document_name: str | None = Form(default=None),
    company_name: str | None = Form(default=None),
    financial_year: str | None = Form(default=None),
    document_type: str | None = Form(default=None),
    db: Session = Depends(get_db),
) -> DocumentUploadResponse:
    """Accept a multipart PDF upload, validate optional metadata, and ingest into ChromaDB."""
    try:
        metadata = DocumentUploadMetadata(
            document_name=document_name,
            company_name=company_name,
            financial_year=financial_year,
            document_type=document_type,
        )
    except PydanticValidationError as exc:
        first_error = exc.errors()[0]["msg"] if exc.errors() else "Invalid metadata."
        raise InputValidationError(first_error) from exc

    try:
        file_bytes = await file.read()
    finally:
        await file.close()

    record = ingest_uploaded_pdf(
        db,
        filename=file.filename or "",
        file_bytes=file_bytes,
        metadata=metadata,
    )
    return DocumentUploadResponse(
        message="Document uploaded and ingested successfully.",
        document=DocumentInfo.model_validate(record),
    )
