# FinSight — AI-Powered Investor Intelligence Platform (Phase 1)

FinSight is a modular Retrieval-Augmented Generation (RAG) financial research assistant built with **LangChain**, **FastAPI**, **ChromaDB**, **Hugging Face Sentence Transformers**, **Google Gemini**, and **React (Vite + TypeScript)**.

## Features (Phase 1)
- **PDF Ingestion Pipeline:** Upload annual reports, quarterly filings, and earnings call transcripts with `pypdf` extraction, non-destructive financial preprocessing, `RecursiveCharacterTextSplitter` chunking (`1000` chars / `200` overlap), and SHA-256 duplicate prevention.
- **Persistent Semantic Search:** Local `sentence-transformers/all-MiniLM-L6-v2` embeddings stored persistently in ChromaDB (`data/chroma_db/`) with metadata filtering (`company_name`, `financial_year`, `document_type`).
- **Grounded Gemini Q&A & Citations:** LangChain LCEL pipeline with conversational follow-up query rewriting, prompt-injection defense (`<retrieved_context>` isolation), verifiable `[document_name, Page X]` citations, and expandable retrieved chunk inspection.
- **REST API + React UI:** Clean separation between FastAPI (`app/`) and React (`frontend/`), backed by SQLite metadata/history tracking (`data/finsight.db`).
- **Evaluation & Testing:** Automated `pytest` suite plus retrieval (`Precision@K`, `Recall@K`, `MRR`) and `RAGAS` evaluation scripts.

---

## Project Structure

```text
FinSight/
├── app/
│   ├── main.py                  # FastAPI entry point & health check
│   ├── api/routes/              # upload.py, documents.py, chat.py
│   ├── api/schemas/             # Pydantic request & response schemas
│   ├── core/                    # config.py, logger.py, exceptions.py
│   ├── database/                # connection.py, models.py (SQLite/SQLAlchemy)
│   ├── embeddings/              # embedding_model.py (HuggingFace)
│   ├── ingestion/               # loader.py, preprocessing.py, chunking.py, metadata.py
│   ├── rag/                     # prompt.py, chain.py, response.py (Gemini LCEL)
│   ├── services/                # document_service.py, chat_service.py
│   └── vectorstore/             # vector_db.py, retriever.py (ChromaDB)
├── frontend/
│   ├── package.json             # Vite + React + TypeScript dependencies
│   └── src/
│       ├── App.tsx              # Main dashboard layout & tabs
│       ├── components/          # Sidebar.tsx, DocumentUpload.tsx, ChatInterface.tsx
│       ├── services/apiClient.ts# REST client communicating with FastAPI
│       └── types/api.ts         # TypeScript request/response interfaces
├── evaluation/                  # test_questions.json, evaluate_retrieval.py, evaluate_rag.py
├── tests/                       # test_ingestion.py, test_retrieval.py, test_rag.py
├── scripts/ingest_documents.py  # Batch CLI ingestion for data/raw/
├── notebooks/                   # experimentation.ipynb
├── .env.example                 # Template environment variables
├── requirements.txt
└── Dockerfile
```

---

## Setup & Installation

### 1. Activate Environment & Install Dependencies
Using the `intell` Conda environment (or a Python `venv`):
```bash
conda activate intell
pip install -r requirements.txt
```

### 2. Configure Environment Variables
Copy `.env.example` to `.env` and add your Google Gemini API key:
```bash
cp .env.example .env
```
Edit `.env`:
```env
GEMINI_API_KEY=your_actual_gemini_api_key
```

---

## Running the Application Locally

### 1. (Optional) Batch-Ingest Local PDFs in `data/raw/`
```bash
python scripts/ingest_documents.py
```

### 2. Start the FastAPI Backend
```bash
uvicorn app.main:app --host 127.0.0.1 --port 8000 --reload
```
- API Docs (Swagger UI): `http://127.0.0.1:8000/docs`
- Health Check: `http://127.0.0.1:8000/health`

### 3. Start the React Frontend (in a second terminal)
```bash
cd frontend
npm install
npm run dev
```
- Dashboard URL: `http://127.0.0.1:5173`

---

## Testing & Evaluation

### Run Unit & Integration Tests
```bash
pytest -v
```

### Run Retrieval Evaluation (`Precision@K`, `Recall@K`, `MRR`)
```bash
python evaluation/evaluate_retrieval.py
```

### Run End-to-End RAG Evaluation (`RAGAS` + Latency)
Requires `GEMINI_API_KEY` in `.env` and ingested documents in ChromaDB:
```bash
python evaluation/evaluate_rag.py
```

---

## Known Limitations (Phase 1)
1. **Text-based PDFs only:** Scanned or image-only PDFs without embedded text layers cannot be parsed (no OCR in Phase 1).
2. **Complex multi-column financial tables:** `pypdf` extracts linear text cleanly for standard tables, but dense multi-column or footnote-heavy layouts may lose visual column alignment.
3. **Dense-only retrieval:** Uses single-vector semantic similarity (`all-MiniLM-L6-v2`); exact ticker/SKU keyword matching (BM25/hybrid search) and cross-encoder reranking are deferred to later phases.
4. **Sequential follow-up history:** Only the most recent 10 turns per `session_id` are included when rewriting follow-up queries.
5. **No authentication/multi-tenancy:** Designed for local single-user/research execution in Phase 1.
