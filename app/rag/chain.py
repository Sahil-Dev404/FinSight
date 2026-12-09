"""LangChain LCEL RAG pipeline connecting ChromaDB retrieval to Google Gemini."""

import time
from dataclasses import dataclass, field
from typing import Any

from langchain_chroma import Chroma
from langchain_core.documents import Document
from langchain_core.language_models.chat_models import BaseChatModel
from langchain_core.messages import AIMessage, BaseMessage, HumanMessage
from langchain_core.output_parsers import StrOutputParser
from langchain_google_genai import ChatGoogleGenerativeAI

from app.core.config import get_settings
from app.core.exceptions import (
    ConfigurationError,
    InputValidationError,
    LLMServiceError,
)
from app.core.logger import get_logger
from app.rag.prompt import (
    build_contextualize_query_prompt,
    build_rag_prompt,
    format_retrieved_context,
)
from app.vectorstore.retriever import retrieve_relevant_chunks

logger = get_logger(__name__)

_NO_EVIDENCE_MESSAGE = (
    "The available uploaded documents do not contain relevant information "
    "to answer this question. Please upload relevant financial reports or broaden your filters."
)


@dataclass
class RAGPipelineResult:
    """Raw output produced by executing the RAG pipeline for a single turn."""

    question: str
    standalone_query: str
    answer: str
    retrieved_documents: list[Document] = field(default_factory=list)
    retrieval_latency_ms: float = 0.0
    total_latency_ms: float = 0.0
    model_name: str = ""


def get_llm(
    *,
    model_name: str | None = None,
    temperature: float | None = None,
) -> ChatGoogleGenerativeAI:
    """Initialize a Google Gemini chat model using LangChain's official integration."""
    settings = get_settings()
    try:
        api_key = settings.require_gemini_api_key()
    except ValueError as exc:
        raise ConfigurationError(str(exc)) from exc

    resolved_model = (model_name or settings.gemini_model).strip()
    resolved_temp = settings.llm_temperature if temperature is None else temperature

    try:
        return ChatGoogleGenerativeAI(
            model=resolved_model,
            temperature=resolved_temp,
            google_api_key=api_key,
            max_retries=2,
            timeout=60,
        )
    except Exception as exc:
        raise LLMServiceError(
            f"Failed to initialize Gemini model '{resolved_model}'.",
            details={"model": resolved_model},
        ) from exc


def normalize_chat_history(
    chat_history: list[BaseMessage | dict[str, Any]] | None,
) -> list[BaseMessage]:
    """Convert chat history dictionaries or LangChain messages into BaseMessage objects."""
    if not chat_history:
        return []

    messages: list[BaseMessage] = []
    for item in chat_history:
        if isinstance(item, BaseMessage):
            messages.append(item)
            continue

        if isinstance(item, dict):
            role = str(item.get("role", "")).strip().lower()
            content = str(item.get("content", "")).strip()
            if not content:
                continue
            if role in {"user", "human"}:
                messages.append(HumanMessage(content=content))
            elif role in {"assistant", "ai", "model"}:
                messages.append(AIMessage(content=content))
            else:
                raise InputValidationError(
                    f"Unsupported chat history role '{role}'.",
                    details={"role": role},
                )
            continue

        raise InputValidationError("Chat history items must be BaseMessage or dict objects.")

    return messages


def _contextualize_question(
    question: str,
    chat_history: list[BaseMessage],
    llm: BaseChatModel,
) -> str:
    """Rewrite a follow-up question into a standalone search query using chat history."""
    if not chat_history:
        return question

    chain = build_contextualize_query_prompt() | llm | StrOutputParser()
    try:
        rewritten = chain.invoke({"chat_history": chat_history, "question": question})
    except Exception as exc:
        raise LLMServiceError(
            "Failed to rewrite follow-up question with Gemini.",
            details={"stage": "contextualize_query"},
        ) from exc

    cleaned = (rewritten or "").strip()
    return cleaned if cleaned else question


def run_rag_pipeline(
    question: str,
    *,
    chat_history: list[BaseMessage | dict[str, Any]] | None = None,
    top_k: int | None = None,
    company_name: str | None = None,
    financial_year: str | int | None = None,
    document_type: str | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    vector_store: Chroma | None = None,
    llm: BaseChatModel | None = None,
) -> RAGPipelineResult:
    """Execute the full conversational RAG flow: rewrite -> retrieve -> generate."""
    cleaned_question = (question or "").strip()
    if not cleaned_question:
        raise InputValidationError("Question cannot be empty.")

    total_start = time.perf_counter()
    settings = get_settings()
    history_messages = normalize_chat_history(chat_history)
    active_llm = llm or get_llm()
    active_model_name = getattr(active_llm, "model", None) or settings.gemini_model

    # Step 1: Rewrite follow-up queries into standalone retrieval queries when history exists.
    standalone_query = _contextualize_question(cleaned_question, history_messages, active_llm)

    # Step 2: Always retrieve fresh evidence from ChromaDB (never skip retrieval).
    retrieval_start = time.perf_counter()
    retrieved_docs = retrieve_relevant_chunks(
        standalone_query,
        top_k=top_k,
        company_name=company_name,
        financial_year=financial_year,
        document_type=document_type,
        document_id=document_id,
        document_ids=document_ids,
        vector_store=vector_store,
    )
    retrieval_latency_ms = (time.perf_counter() - retrieval_start) * 1000.0

    # Step 3: If nothing matched in the vector store, refuse gracefully without calling LLM.
    if not retrieved_docs:
        total_latency_ms = (time.perf_counter() - total_start) * 1000.0
        logger.info("No chunks retrieved for query; returning insufficient-evidence response.")
        return RAGPipelineResult(
            question=cleaned_question,
            standalone_query=standalone_query,
            answer=_NO_EVIDENCE_MESSAGE,
            retrieved_documents=[],
            retrieval_latency_ms=round(retrieval_latency_ms, 2),
            total_latency_ms=round(total_latency_ms, 2),
            model_name=active_model_name,
        )

    # Step 4: Build grounded prompt and invoke Gemini via LCEL.
    formatted_context = format_retrieved_context(retrieved_docs)
    answer_chain = build_rag_prompt() | active_llm | StrOutputParser()

    try:
        answer = answer_chain.invoke(
            {
                "context": formatted_context,
                "chat_history": history_messages,
                "question": cleaned_question,
            }
        )
    except Exception as exc:
        raise LLMServiceError(
            "Gemini failed to generate a grounded response.",
            details={"model": active_model_name},
        ) from exc

    total_latency_ms = (time.perf_counter() - total_start) * 1000.0
    logger.info(
        "RAG pipeline completed in %.1f ms (retrieval=%.1f ms, chunks=%d).",
        total_latency_ms,
        retrieval_latency_ms,
        len(retrieved_docs),
    )
    return RAGPipelineResult(
        question=cleaned_question,
        standalone_query=standalone_query,
        answer=(answer or "").strip(),
        retrieved_documents=retrieved_docs,
        retrieval_latency_ms=round(retrieval_latency_ms, 2),
        total_latency_ms=round(total_latency_ms, 2),
        model_name=active_model_name,
    )
