"""End-to-end RAG evaluation using RAGAS metrics and latency measurements."""

import argparse
import json
import sys
from pathlib import Path
from typing import Any

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import BASE_DIR, get_settings
from app.core.exceptions import ConfigurationError
from app.rag.chain import get_llm, run_rag_pipeline
from app.rag.response import build_rag_response
from app.vectorstore.vector_db import get_collection_stats, get_vector_store


def evaluate_rag(
    dataset_path: Path,
    *,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Run the full RAG pipeline and score answers with RAGAS when GEMINI_API_KEY is set."""
    settings = get_settings()
    k = top_k or settings.retriever_top_k
    questions: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    store = get_vector_store()
    stats = get_collection_stats(vector_store=store)
    if stats["total_chunks"] == 0:
        raise RuntimeError(
            "ChromaDB collection is empty. Run `python scripts/ingest_documents.py` first."
        )

    try:
        llm = get_llm()
    except ConfigurationError as exc:
        raise RuntimeError(
            f"Cannot run live RAG generation/RAGAS evaluation: {exc.message}"
        ) from exc

    records: list[dict[str, Any]] = []
    retrieval_latencies: list[float] = []
    total_latencies: list[float] = []

    for item in questions:
        raw = run_rag_pipeline(
            item["question"],
            top_k=k,
            company_name=item.get("company_name"),
            financial_year=item.get("financial_year"),
            vector_store=store,
            llm=llm,
        )
        formatted = build_rag_response(raw)
        retrieval_latencies.append(formatted.retrieval_latency_ms)
        total_latencies.append(formatted.total_latency_ms)

        records.append(
            {
                "user_input": item["question"],
                "response": formatted.answer,
                "retrieved_contexts": [c.content for c in formatted.retrieved_contexts],
                "reference": item["ground_truth_answer"],
            }
        )

    # Evaluate answer & context quality with RAGAS using Gemini + local embeddings.
    from datasets import Dataset
    from ragas import evaluate as ragas_evaluate
    from ragas.embeddings import LangchainEmbeddingsWrapper
    from ragas.llms import LangchainLLMWrapper
    from ragas.metrics import (
        answer_relevancy,
        context_precision,
        context_recall,
        faithfulness,
    )

    from app.embeddings.embedding_model import get_embedding_model

    ragas_dataset = Dataset.from_list(records)
    ragas_result = ragas_evaluate(
        dataset=ragas_dataset,
        metrics=[faithfulness, answer_relevancy, context_precision, context_recall],
        llm=LangchainLLMWrapper(llm),
        embeddings=LangchainEmbeddingsWrapper(get_embedding_model()),
    )

    n = len(records)
    return {
        "top_k": k,
        "num_questions": n,
        "mean_retrieval_latency_ms": round(sum(retrieval_latencies) / n, 2),
        "mean_total_latency_ms": round(sum(total_latencies) / n, 2),
        "ragas_scores": ragas_result.to_pandas().mean(numeric_only=True).to_dict(),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FinSight end-to-end RAG with RAGAS.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=BASE_DIR / "evaluation" / "test_questions.json",
        help="Path to JSON evaluation dataset.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Top-K chunks to retrieve.")
    args = parser.parse_args()

    report = evaluate_rag(args.dataset, top_k=args.top_k)
    print(json.dumps(report, indent=2, default=str))


if __name__ == "__main__":
    main()
