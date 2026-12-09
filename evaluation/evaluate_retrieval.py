"""Retrieval evaluation script measuring Precision@K, Recall@K, MRR, and latency."""

import argparse
import json
import sys
import time
from pathlib import Path
from typing import Any

# Allow running directly as `python evaluation/evaluate_retrieval.py`.
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import BASE_DIR, get_settings
from app.vectorstore.retriever import retrieve_relevant_chunks
from app.vectorstore.vector_db import get_collection_stats, get_vector_store


def compute_precision_at_k(retrieved_pages: list[int], relevant_pages: set[int], k: int) -> float:
    """Fraction of top-K retrieved chunks whose page_number is in relevant_pages."""
    top = retrieved_pages[:k]
    if not top:
        return 0.0
    hits = sum(1 for page in top if page in relevant_pages)
    return hits / len(top)


def compute_recall_at_k(retrieved_pages: list[int], relevant_pages: set[int], k: int) -> float:
    """Fraction of ground-truth relevant pages found within top-K retrieved chunks."""
    if not relevant_pages:
        return 0.0
    found = set(retrieved_pages[:k]) & relevant_pages
    return len(found) / len(relevant_pages)


def compute_mrr(retrieved_pages: list[int], relevant_pages: set[int]) -> float:
    """Reciprocal rank of the first retrieved chunk from a ground-truth page."""
    for rank, page in enumerate(retrieved_pages, start=1):
        if page in relevant_pages:
            return 1.0 / rank
    return 0.0


def evaluate_retrieval(
    dataset_path: Path,
    *,
    top_k: int | None = None,
) -> dict[str, Any]:
    """Run retrieval evaluation across all questions in ``test_questions.json``."""
    settings = get_settings()
    k = top_k or settings.retriever_top_k
    questions: list[dict[str, Any]] = json.loads(dataset_path.read_text(encoding="utf-8"))

    store = get_vector_store()
    stats = get_collection_stats(vector_store=store)
    if stats["total_chunks"] == 0:
        raise RuntimeError(
            "ChromaDB collection is empty. Ingest documents first "
            "(e.g., `python scripts/ingest_documents.py`)."
        )

    per_question: list[dict[str, Any]] = []
    for item in questions:
        t0 = time.perf_counter()
        docs = retrieve_relevant_chunks(
            item["question"],
            top_k=k,
            company_name=item.get("company_name"),
            financial_year=item.get("financial_year"),
            vector_store=store,
        )
        latency_ms = (time.perf_counter() - t0) * 1000.0

        retrieved_pages = [int(d.metadata.get("page_number", 0)) for d in docs]
        relevant_pages = {int(p) for p in item.get("relevant_pages", [])}

        p_at_k = compute_precision_at_k(retrieved_pages, relevant_pages, k)
        r_at_k = compute_recall_at_k(retrieved_pages, relevant_pages, k)
        mrr = compute_mrr(retrieved_pages, relevant_pages)

        per_question.append(
            {
                "id": item["id"],
                "question": item["question"],
                "relevant_pages": sorted(relevant_pages),
                "retrieved_pages": retrieved_pages,
                "precision_at_k": round(p_at_k, 4),
                "recall_at_k": round(r_at_k, 4),
                "mrr": round(mrr, 4),
                "retrieval_latency_ms": round(latency_ms, 2),
            }
        )

    n = len(per_question)
    summary = {
        "top_k": k,
        "num_questions": n,
        "indexed_chunks": stats["total_chunks"],
        "mean_precision_at_k": round(sum(r["precision_at_k"] for r in per_question) / n, 4),
        "mean_recall_at_k": round(sum(r["recall_at_k"] for r in per_question) / n, 4),
        "mean_mrr": round(sum(r["mrr"] for r in per_question) / n, 4),
        "mean_retrieval_latency_ms": round(
            sum(r["retrieval_latency_ms"] for r in per_question) / n, 2
        ),
        "results": per_question,
    }
    return summary


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate FinSight ChromaDB retrieval quality.")
    parser.add_argument(
        "--dataset",
        type=Path,
        default=BASE_DIR / "evaluation" / "test_questions.json",
        help="Path to JSON evaluation dataset.",
    )
    parser.add_argument("--top-k", type=int, default=None, help="Top-K chunks to retrieve.")
    args = parser.parse_args()

    report = evaluate_retrieval(args.dataset, top_k=args.top_k)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
