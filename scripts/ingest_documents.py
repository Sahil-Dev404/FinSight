"""CLI script to batch-ingest local financial PDFs from data/raw/ into ChromaDB and SQLite."""

import argparse
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from app.core.config import get_settings
from app.core.exceptions import DuplicateDocumentError
from app.core.logger import get_logger, setup_logging
from app.database.connection import get_session_factory, init_db
from app.services.document_service import ingest_local_pdf

logger = get_logger(__name__)


def ingest_directory(raw_dir: Path) -> None:
    """Ingest all PDF files found in ``raw_dir``, skipping duplicates cleanly."""
    setup_logging()
    init_db()

    pdf_files = sorted(raw_dir.glob("*.pdf"))
    if not pdf_files:
        print(f"No PDF files found in {raw_dir}")
        return

    session_factory = get_session_factory()
    with session_factory() as db:
        for pdf_path in pdf_files:
            t0 = time.perf_counter()
            try:
                record = ingest_local_pdf(db, file_path=pdf_path)
                elapsed_s = time.perf_counter() - t0
                print(
                    f"[INGESTED] {record.source_filename} -> id={record.document_id} "
                    f"({record.total_pages} pages, {record.total_chunks} chunks) in {elapsed_s:.2f}s"
                )
            except DuplicateDocumentError as exc:
                print(f"[SKIPPED DUPLICATE] {pdf_path.name}: {exc.message}")
            except Exception as exc:
                print(f"[FAILED] {pdf_path.name}: {exc}")


def main() -> None:
    settings = get_settings()
    settings.ensure_directories()

    parser = argparse.ArgumentParser(description="Batch-ingest financial PDFs into FinSight.")
    parser.add_argument(
        "--dir",
        type=Path,
        default=settings.raw_data_path,
        help="Directory containing PDF files (defaults to data/raw/).",
    )
    args = parser.parse_args()
    ingest_directory(args.dir)


if __name__ == "__main__":
    main()
