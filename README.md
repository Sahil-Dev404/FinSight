# FinSight — Financial Document RAG & Citation Engine

![FinSight Portfolio Cover](./finsight_portfolio_cover.png)

**FinSight** is a modular, production-structured **Retrieval-Augmented Generation (RAG)** system for analyzing corporate financial filings (Form 10-K annual reports, Form 10-Q quarterly filings, and earnings call transcripts). Built with **LangChain (LCEL)**, **Google Gemini**, **Hugging Face Sentence Transformers**, **ChromaDB**, **FastAPI**, **SQLAlchemy (SQLite)**, and **React + TypeScript**, FinSight retrieves grounded evidence across multiple companies and reporting periods with verifiable page-level source citations.

---

## Key Engineering Highlights

- **Security-First PDF Ingestion:** Validates `.pdf` extensions, upload size limits, and `%PDF-` magic headers, prevents duplicate uploads via SHA-256 `file_hash`, normalizes extraction noise without altering financial figures (`$`, `%`, `(1,234)` negatives, table line breaks), and splits text into overlapping `1,000`-character chunks (`200`-char overlap) linked to exact 1-based PDF page numbers.
- **Persistent Semantic Search & Metadata Filtering:** Embeds chunks locally using `sentence-transformers/all-MiniLM-L6-v2` (`384`-dim unit-normalized vectors) in persistent ChromaDB (`data/chroma_db/`) with `$and` / `$in` metadata filtering (`company_name`, `financial_year`, `document_type`, `document_id`) and idempotent `chunk_id` upserts.
- **Grounded Conversational RAG:** Uses LangChain Expression Language (`prompt | llm | StrOutputParser()`) with Google Gemini (`gemini-3.5-flash-lite`), rewriting conversational follow-ups into standalone retrieval queries while isolating PDF text inside `<retrieved_context>` tags to mitigate indirect prompt injection.
- **Verifiable Citations & Synchronized Cleanup:** Extracts deduplicated page-level citations strictly from retrieved chunks (explicitly flagging insufficient evidence instead of fabricating sources) and deletes documents atomically across SQLite, ChromaDB, raw uploads, and `data/processed/` JSON snapshots.
- **Quantitative Evaluation & Testing:** Includes a 10-test `pytest` suite, an information-retrieval benchmark (`Precision@K`, `Recall@K`, `MRR`, latency), and a `RAGAS` evaluation pipeline.

---

## System Architecture

```mermaid
flowchart LR
    UI["React + TypeScript UI<br/>(frontend/)"] -->|REST JSON / Multipart| API["FastAPI Routes<br/>(upload, documents, chat)"]
    API --> SVC["Service Layer<br/>(document_service, chat_service)"]
    SVC --> ING["Ingestion Pipeline<br/>(PyPDF → Clean → Split → Metadata)"]
    ING --> EMB["HuggingFace Embeddings<br/>(all-MiniLM-L6-v2)"]
    EMB --> VDB["Persistent ChromaDB<br/>(data/chroma_db/)"]
    SVC --> DB["SQLite / SQLAlchemy<br/>(documents & chat_messages)"]
    SVC --> RAG["LangChain LCEL + Gemini<br/>(Rewrite → Retrieve → Cite)"]
    VDB --> RAG
```

---

## Technology Stack

| Layer | Technology | Purpose |
|---|---|---|
| **LLM Integration** | LangChain (LCEL) + `langchain-google-genai` (`gemini-3.5-flash-lite`) | Follow-up query rewriting and grounded answer generation |
| **Embeddings** | Hugging Face `sentence-transformers/all-MiniLM-L6-v2` | Local 384-dim cosine-normalized dense vectors |
| **Vector Store** | ChromaDB (`langchain-chroma`) | Persistent local vector index with metadata filtering |
| **PDF Extraction** | PyPDF | Page-by-page text extraction preserving 1-based page numbers |
| **Backend API** | FastAPI + Pydantic v2 + Uvicorn | Validated REST API with global domain exception mapping |
| **Relational DB** | SQLite + SQLAlchemy 2.0 | Document inventory, SHA-256 deduplication, and chat history |
| **Frontend UI** | React 19 + TypeScript + Vite | Dashboard, metadata filters, upload manager, citation & chunk inspector |
| **Testing & Eval** | Pytest + RAGAS | Unit/integration tests, IR metrics (`Precision@K`, `Recall@K`, `MRR`), RAG quality |

---

## REST API Endpoints

| Method | Endpoint | Description |
|---|---|---|
| `GET` | `/health` | Service status, indexed document/chunk counts, and Gemini key status |
| `POST` | `/documents/upload` | Upload PDF + optional metadata (`company_name`, `financial_year`, `document_type`) |
| `GET` | `/documents` | List uploaded documents with optional metadata filters |
| `GET` | `/documents/{document_id}` | Retrieve metadata and processing status for one document |
| `DELETE` | `/documents/{document_id}` | Delete document metadata, disk files, and all ChromaDB vectors |
| `POST` | `/chat` | Ask single-turn or conversational questions with metadata filtering and citations |
| `GET` | `/chat/history` | Retrieve persisted conversation turns and citations (`session_id`, `limit`) |
| `DELETE` | `/chat/history` | Clear persisted chat history for a session (or all sessions) |

Interactive Swagger documentation is available at `http://127.0.0.1:8000/docs` when the backend is running.

---

## Verified Benchmarks & Test Results

- **Indexed Corpus:** `1,393` chunks across `298` pages (`apple_2026_annual_report.pdf` + `nvidia_2026_annual_report.pdf`).
- **Retrieval Benchmark (`evaluation/evaluate_retrieval.py`, 8 verified Apple 10-K questions, `top_k=5`):**
  - **Mean Precision@5:** `0.35`
  - **Mean Recall@5:** `0.4792`
  - **Mean MRR:** `0.6875`
  - **Mean Retrieval Latency:** `14.54–15.04 ms`
- **Automated Test Suite (`pytest -v`):** **`10/10 passed`** covering ingestion, preprocessing, embeddings, ChromaDB persistence/filtering/deletion, RAG citations, SQLite chat persistence, and FastAPI routes.

---

## Project Structure

```text
FinSight/
├── app/
│   ├── main.py                      # FastAPI app factory, lifespan, CORS, /health, error handlers
│   ├── api/
│   │   ├── routes/                  # upload.py, documents.py, chat.py
│   │   └── schemas/                 # request.py, response.py (Pydantic v2)
│   ├── core/                        # config.py, logger.py, exceptions.py
│   ├── database/                    # connection.py, models.py (SQLAlchemy 2.0)
│   ├── embeddings/                  # embedding_model.py (cached HuggingFace wrapper)
│   ├── ingestion/                   # loader.py, preprocessing.py, chunking.py, metadata.py
│   ├── rag/                         # prompt.py, chain.py, response.py (LCEL + citations)
│   ├── services/                    # document_service.py, chat_service.py
│   └── vectorstore/                 # vector_db.py, retriever.py (ChromaDB)
├── frontend/
│   ├── package.json                 # Vite + React + TypeScript configuration
│   └── src/
│       ├── App.tsx                  # Dashboard metrics, tabs, and session state
│       ├── components/              # Sidebar.tsx, DocumentUpload.tsx, ChatInterface.tsx
│       ├── services/apiClient.ts    # Typed Fetch API client
│       ├── styles/app.css           # Clean light financial dashboard styles
│       └── types/api.ts             # TypeScript API contracts
├── notebooks/
│   ├── 01_foundation_and_ingestion.ipynb
│   ├── 02_embeddings_and_chromadb.ipynb
│   ├── 03_rag_pipeline_and_evaluation.ipynb
│   ├── 04_backend_api_and_react_architecture.ipynb
│   └── experimentation.ipynb
├── evaluation/                      # test_questions.json, evaluate_retrieval.py, evaluate_rag.py
├── tests/                           # test_ingestion.py, test_retrieval.py, test_rag.py
├── scripts/ingest_documents.py      # Batch CLI ingestion for data/raw/
├── .env.example                     # Environment variable template
├── requirements.txt
└── Dockerfile
```

---

## Setup & Installation

### 1. Python Environment & Backend Dependencies
```bash
conda activate intell
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google Gemini API key:
```bash
cp .env.example .env
```
Update `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Install Frontend Dependencies
```bash
cd frontend
npm install
```

---

## Running Locally

### Option A: Run Backend + React Frontend
1. **(Optional) Batch-ingest PDFs placed in `data/raw/`:**
   ```bash
   python scripts/ingest_documents.py
   ```
2. **Start the FastAPI backend:**
   ```bash
   uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
   ```
   - Swagger UI: `http://127.0.0.1:8000/docs`
   - Health Check: `http://127.0.0.1:8000/health`
3. **Start the React frontend (second terminal):**
   ```bash
   cd frontend
   npm run dev
   ```
   - Web App: `http://127.0.0.1:5173`

### Option B: Run Backend via Docker
```bash
docker build -t finsight-api .
docker run --env-file .env -p 8000:8000 finsight-api
```

---

## Testing, Evaluation & Learning Notebooks

- **Run Pytest Suite:**
  ```bash
  pytest -v
  ```
- **Run Retrieval Evaluation (`Precision@K`, `Recall@K`, `MRR`, latency):**
  ```bash
  python evaluation/evaluate_retrieval.py
  ```
- **Run End-to-End RAG Evaluation (`RAGAS` + latency, requires `GEMINI_API_KEY`):**
  ```bash
  python evaluation/evaluate_rag.py
  ```
- **Interactive Learning Notebooks (`notebooks/`):**
  Work through `01_foundation_and_ingestion.ipynb` → `04_backend_api_and_react_architecture.ipynb` using the `intell` kernel to understand and practice every layer from scratch.

---

## Known Limitations & Roadmap

### Phase 1 Limitations
1. **Text-based PDFs only:** Scanned/image-only PDFs without embedded text layers are rejected (no OCR yet).
2. **Linear table extraction:** `pypdf` preserves single-line row breaks well for standard disclosures, though dense multi-column financial statements can lose horizontal column alignment.
3. **Dense-only retrieval:** Single-vector cosine search (`all-MiniLM-L6-v2`) can miss exact accounting line items or ticker strings compared to hybrid retrieval.
4. **Windowed history & single-user scope:** Loads the latest 10 turns per `session_id` for follow-up rewriting; no user auth or multi-tenancy in Phase 1.

### Planned Phase 2+ Advancements
- **Hybrid Search (BM25 + Dense + Reciprocal Rank Fusion)** and **Cross-Encoder Reranking** to boost `Recall@5` and `MRR` on tabular financial items.
- **Multi-Company Query Decomposition** so comparative prompts retrieve balanced evidence per ticker automatically.
- **Layout-Aware Table Parsing + OCR**, **SSE Token Streaming**, and **Deterministic Financial Ratio Calculation Tools (LangGraph)**.
