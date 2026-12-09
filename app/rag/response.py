"""Structured RAG response formatting and verifiable source citation extraction."""

from langchain_core.documents import Document
from pydantic import BaseModel, Field

from app.core.logger import get_logger
from app.rag.chain import RAGPipelineResult

logger = get_logger(__name__)

_DEFAULT_EXCERPT_CHARS = 350
_NO_CITATION_WARNING = (
    "This response lacks a verifiable source citation because no supporting "
    "document excerpts with valid source metadata were retrieved."
)


class SourceCitation(BaseModel):
    """A verifiable citation derived strictly from an actually retrieved chunk."""

    document_id: str
    document_name: str
    source_filename: str
    company_name: str
    financial_year: str
    document_type: str
    page_number: int
    chunk_id: str
    similarity_score: float | None = None
    excerpt: str


class RetrievedContextItem(BaseModel):
    """Full retrieved chunk payload exposed for transparent context inspection."""

    chunk_id: str
    document_id: str
    document_name: str
    company_name: str
    financial_year: str
    page_number: int
    similarity_score: float | None = None
    content: str


class RAGResponse(BaseModel):
    """Validated end-to-end RAG response returned by the pipeline and services."""

    question: str
    standalone_query: str
    answer: str
    citations: list[SourceCitation] = Field(default_factory=list)
    retrieved_contexts: list[RetrievedContextItem] = Field(default_factory=list)
    has_verifiable_citation: bool = False
    citation_warning: str | None = None
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    model_name: str = ""


def _truncate_excerpt(text: str, max_chars: int = _DEFAULT_EXCERPT_CHARS) -> str:
    """Shorten a passage cleanly at a word boundary for citation display."""
    cleaned = " ".join((text or "").split())
    if len(cleaned) <= max_chars:
        return cleaned
    clipped = cleaned[:max_chars].rsplit(" ", 1)[0].rstrip()
    return f"{clipped}..."


def extract_citations(
    documents: list[Document],
    *,
    max_excerpt_chars: int = _DEFAULT_EXCERPT_CHARS,
) -> list[SourceCitation]:
    """Build deduplicated page-level citations strictly from retrieved Documents.

    Deduplicates repeated hits from the same ``(document_id, page_number)`` so
    users see clean citations while keeping the top-ranked passage excerpt.
    """
    citations: list[SourceCitation] = []
    seen_pages: set[tuple[str, int]] = set()

    for doc in documents:
        meta = doc.metadata or {}
        source_filename = str(meta.get("source_filename") or "").strip()
        document_name = str(meta.get("document_name") or source_filename).strip()
        page_number = meta.get("page_number")

        # Never fabricate citations when essential source/page metadata is missing.
        if not document_name or not isinstance(page_number, int) or page_number < 1:
            logger.warning("Skipping citation for chunk missing valid document_name or page_number.")
            continue

        document_id = str(meta.get("document_id") or "")
        dedup_key = (document_id or document_name, page_number)
        if dedup_key in seen_pages:
            continue
        seen_pages.add(dedup_key)

        raw_score = meta.get("similarity_score")
        similarity_score = float(raw_score) if isinstance(raw_score, (int, float)) else None

        citations.append(
            SourceCitation(
                document_id=document_id,
                document_name=document_name,
                source_filename=source_filename or document_name,
                company_name=str(meta.get("company_name") or "Unknown"),
                financial_year=str(meta.get("financial_year") or ""),
                document_type=str(meta.get("document_type") or "financial_document"),
                page_number=page_number,
                chunk_id=str(meta.get("chunk_id") or ""),
                similarity_score=similarity_score,
                excerpt=_truncate_excerpt(doc.page_content, max_chars=max_excerpt_chars),
            )
        )

    return citations


def extract_retrieved_contexts(documents: list[Document]) -> list[RetrievedContextItem]:
    """Convert retrieved LangChain Documents into inspectable context items."""
    items: list[RetrievedContextItem] = []
    for doc in documents:
        meta = doc.metadata or {}
        raw_score = meta.get("similarity_score")
        similarity_score = float(raw_score) if isinstance(raw_score, (int, float)) else None
        items.append(
            RetrievedContextItem(
                chunk_id=str(meta.get("chunk_id") or ""),
                document_id=str(meta.get("document_id") or ""),
                document_name=str(meta.get("document_name") or meta.get("source_filename") or "Unknown"),
                company_name=str(meta.get("company_name") or "Unknown"),
                financial_year=str(meta.get("financial_year") or ""),
                page_number=int(meta.get("page_number") or 0),
                similarity_score=similarity_score,
                content=doc.page_content,
            )
        )
    return items


def build_rag_response(
    result: RAGPipelineResult,
    *,
    max_excerpt_chars: int = _DEFAULT_EXCERPT_CHARS,
) -> RAGResponse:
    """Format a raw ``RAGPipelineResult`` into a citation-verified ``RAGResponse``."""
    citations = extract_citations(
        result.retrieved_documents,
        max_excerpt_chars=max_excerpt_chars,
    )
    retrieved_contexts = extract_retrieved_contexts(result.retrieved_documents)
    has_citation = len(citations) > 0

    return RAGResponse(
        question=result.question,
        standalone_query=result.standalone_query,
        answer=result.answer,
        citations=citations,
        retrieved_contexts=retrieved_contexts,
        has_verifiable_citation=has_citation,
        citation_warning=None if has_citation else _NO_CITATION_WARNING,
        retrieval_latency_ms=result.retrieval_latency_ms,
        total_latency_ms=result.total_latency_ms,
        model_name=result.model_name,
    )
