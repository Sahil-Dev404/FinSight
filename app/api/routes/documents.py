"""FastAPI routes for listing, inspecting, and deleting financial documents."""

from fastapi import APIRouter, Depends, Query
from sqlalchemy.orm import Session

from app.api.schemas.response import (
    DocumentDeleteResponse,
    DocumentInfo,
    DocumentListResponse,
)
from app.database.connection import get_db
from app.services.document_service import (
    delete_document,
    get_document,
    list_documents,
)

router = APIRouter(prefix="/documents", tags=["Documents"])


@router.get(
    "",
    response_model=DocumentListResponse,
    summary="List uploaded financial documents",
)
def list_documents_route(
    company_name: str | None = Query(default=None, description="Filter by company name."),
    financial_year: str | None = Query(default=None, description="Filter by financial year."),
    document_type: str | None = Query(default=None, description="Filter by document type."),
    db: Session = Depends(get_db),
) -> DocumentListResponse:
    """Return uploaded documents ordered newest first with optional metadata filters."""
    records = list_documents(
        db,
        company_name=company_name,
        financial_year=financial_year,
        document_type=document_type,
    )
    items = [DocumentInfo.model_validate(record) for record in records]
    return DocumentListResponse(total=len(items), documents=items)


@router.get(
    "/{document_id}",
    response_model=DocumentInfo,
    summary="Retrieve metadata for a single document",
)
def get_document_route(
    document_id: str,
    db: Session = Depends(get_db),
) -> DocumentInfo:
    """Return metadata and status for the requested document ID."""
    record = get_document(db, document_id)
    return DocumentInfo.model_validate(record)


@router.delete(
    "/{document_id}",
    response_model=DocumentDeleteResponse,
    summary="Delete a document and its ChromaDB vector embeddings",
)
def delete_document_route(
    document_id: str,
    db: Session = Depends(get_db),
) -> DocumentDeleteResponse:
    """Delete a document from SQLite, disk snapshots, and ChromaDB."""
    deleted_vectors = delete_document(db, document_id)
    return DocumentDeleteResponse(
        message="Document and its vector embeddings deleted successfully.",
        document_id=document_id,
        deleted_vectors=deleted_vectors,
    )
