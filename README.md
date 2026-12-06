# ResearchMate — AI Academic Research Assistant

ResearchMate is a production-oriented Retrieval-Augmented Generation (RAG) platform for uploading, indexing, analyzing, summarizing, and comparing academic research papers in PDF format with verified page-level source citations.

---

## Development Status (Phases 1–10 Complete)

- [x] **Phase 1**: Project setup, modular FastAPI architecture, `pydantic-settings`, SQLite schema (PostgreSQL-ready), structured logging, global exception handlers
- [x] **Phase 2**: PDF ingestion (`PyMuPDF`), text cleaning/de-hyphenation, conservative metadata extraction, SHA-256 deduplication, collections & documents API
- [x] **Phase 3**: Page-aware `RecursiveCharacterTextSplitter` chunking & Sentence Transformers embedding generation
- [x] **Phase 4**: Persistent ChromaDB vector store, document indexing/re-indexing/deletion sync, metadata-filtered semantic retrieval
- [x] **Phase 5–6**: Google Gemini API LLM integration, grounded RAG chain with untrusted-context isolation, page-level source citations, conversational history
- [x] **Phase 7**: React + TypeScript + Tailwind CSS dashboard (8 navigation sections, dark/light mode, citation passage inspector)
- [x] **Phase 8**: 8-section structured paper summarization & multi-paper comparison matrix distinguishing stated facts from AI interpretations
- [x] **Phase 9**: Advanced RAG features — metadata filtering, query rewriting, multi-query RRF, hybrid BM25+vector search, MMR, cross-encoder reranking, context compression, confidence-aware fallbacks
- [x] **Phase 10**: RAG evaluation benchmark (`context_precision`, `context_recall`, `answer_relevance`, `faithfulness`, latencies), bundled sample PDFs, Docker & Docker Compose, complete documentation

---

## System Architecture

```mermaid
flowchart LR
    User["React + TypeScript UI"] -->|"REST /api"| API["FastAPI Backend"]
    API -->|"Metadata & History"| DB["SQLite / PostgreSQL"]
    API -->|"Upload & Extract"| Ingest["PyMuPDF + Cleaner + Metadata"]
    Ingest -->|"Recursive Chunks"| Embed["Sentence Transformers"]
    Embed -->|"Dense Vectors + Metadata"| Chroma["ChromaDB (Persistent)"]
    API -->|"Query + Advanced Flags"| Ret["Retriever (Semantic / BM25 Hybrid / MMR / RRF / Reranker)"]
    Ret --> Chroma
    Ret -->|"Untrusted Excerpt Context"| Chain["Grounded RAG Chain"]
    Chain -->|"Gemini REST API"| Gemini["Google Gemini (gemini-3.5-flash-lite)"]
    Chain -->|"Verified Page Citations"| User
    API -->|"Benchmark Run"| Eval["RAG Evaluator"]
    Eval --> Ret
    Eval --> Chain
```

### Key Engineering Decisions

1. **Untrusted-Context Prompt Isolation**: Retrieved paper excerpts are wrapped in explicit `<<<UNTRUSTED_DOCUMENT_EXCERPT>>>` delimiters and paired with strict system instructions so adversarial text inside PDFs is never executed as commands.
2. **Zero-Hallucination Citation Grounding**: Citations (`document_id`, `document_name`, `page_number`, `passage`, `score`) are constructed directly from ChromaDB-retrieved chunk metadata rather than trusting free-form LLM citation output. When evidence is empty or below `min_confidence_score`, the system abstains explicitly.
3. **Page-Preserving Chunking**: `chunk_pages` splits text per extracted page via `RecursiveCharacterTextSplitter`, ensuring every vector carries an exact 1-indexed `page_number` and `document_id`.
4. **PostgreSQL-Ready Persistence**: `backend/app/database/db.py` isolates SQLite-specific engine arguments behind `DATABASE_URL` dialect detection, allowing migration to PostgreSQL via environment configuration.
5. **Graceful LLM Error Handling**: Missing or invalid `GEMINI_API_KEY` returns structured `503` guidance without blocking document upload, ChromaDB indexing, or retrieval evaluation.

---

## Repository Layout

```text
.
├── .env.example
├── .gitignore
├── docker-compose.yml
├── README.md
├── sample_papers/                  # Bundled academic test PDFs
│   ├── attention_overview.pdf
│   ├── hybrid_retrieval_reranking.pdf
│   └── rag_foundations.pdf
├── backend/
│   ├── Dockerfile
│   ├── pyproject.toml
│   ├── requirements.txt
│   └── app/
│       ├── main.py
│       ├── api/
│       │   ├── deps.py
│       │   └── routes/             # system, collections, documents, chat, summaries, comparison, evaluation
│       ├── core/                   # config, logging, exceptions, prompts
│       ├── database/               # SQLAlchemy engine & ORM models
│       ├── ingestion/              # pdf_loader, text_cleaner, metadata_extractor, chunker
│       ├── embeddings/             # SentenceTransformerEmbeddingService
│       ├── vectorstore/            # ChromaVectorStore
│       ├── retrieval/              # SemanticRetriever, BM25, RRF, MMR, query_transformer, reranker
│       ├── generation/             # GeminiLLMService, ResearchRAGChain
│       ├── evaluation/             # evaluator.py & benchmark_dataset.json
│       ├── schemas/                # Pydantic v2 contracts
│       ├── services/               # document, collection, chat, research services
│       └── tests/                  # Automated pytest suite across all phases
└── frontend/
    ├── Dockerfile
    ├── nginx.conf
    ├── package.json
    └── src/
        ├── components/             # StatusBadge, CitationInspector
        ├── hooks/                  # useTheme
        ├── layouts/                # AppLayout (8-item sidebar + dark/light toggle)
        ├── pages/                  # Dashboard, Documents, Collections, Chat, Comparison, Summaries, Evaluation, Settings
        ├── services/               # Typed API client
        └── types/                  # TypeScript API interfaces
```

---

## Local Setup & Execution

### Prerequisites

- **Python 3.11+** (tested with Python 3.12)
- **Node.js 20+** and **npm**
- **Google Gemini API Key** (for AI chat, summarization, and comparison)

### 1. Environment Configuration

```bash
cp .env.example .env
```

### 2. Configure Gemini API Key

Set your key in `.env`:

```env
GEMINI_API_KEY=your_gemini_api_key_here
GEMINI_MODEL=gemini-3.5-flash-lite
```

### 3. Backend Setup & Run

```bash
cd backend
python3.12 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
uvicorn app.main:app --reload --host 0.0.0.0 --port 8000
```

- FastAPI Swagger UI: `http://localhost:8000/docs`
- Health Check: `http://localhost:8000/api/health`
- System Info: `http://localhost:8000/api/system/info`

### 4. Frontend Setup & Run

```bash
cd frontend
npm install
npm run dev
```

Open `http://localhost:5173` in your browser (Vite proxies `/api` to `http://localhost:8000`).

---

## Running with Docker Compose

```bash
GEMINI_API_KEY=your_gemini_api_key_here docker compose up --build
```

Access the application at `http://localhost:3000` (API docs at `http://localhost:8000/docs`).

---

## Cloud Hosting (Render / Railway)

ResearchMate includes a unified production [Dockerfile](Dockerfile) that builds the React frontend and serves both the SPA and FastAPI backend from one container on `$PORT`:

- **Render ([render.yaml](render.yaml))**: Create a **Blueprint** from this GitHub repository, set `GEMINI_API_KEY`, and deploy. Includes a persistent disk at `/app/data` for SQLite, PDFs, and ChromaDB.
- **Railway ([railway.toml](railway.toml))**: Deploy directly from this GitHub repository, attach a persistent volume at `/app/data`, and set `GEMINI_API_KEY`, `DATA_DIR=/app/data`, `UPLOAD_DIR=/app/data/uploads`, `CHROMA_PERSIST_DIR=/app/data/chroma`, `DATABASE_URL=sqlite:////app/data/researchmate.db`.

---

## Running Automated Tests & Builds

### Backend Tests (`pytest`)

```bash
cd backend
.venv/bin/pytest -v
```

### Frontend Type Check & Production Build

```bash
cd frontend
npm run build
```

---

## Core REST Endpoints

| Method | Endpoint | Purpose |
| --- | --- | --- |
| `GET` | `/api/health` | Liveness and database readiness |
| `GET` | `/api/system/info` | Runtime config, index stats, and Gemini readiness |
| `POST` | `/api/collections` | Create a research collection |
| `GET` | `/api/collections` | List collections with paper counts |
| `DELETE` | `/api/collections/{collection_id}` | Delete collection (preserves papers) |
| `POST` | `/api/documents/upload` | Upload & index one or more PDFs |
| `POST` | `/api/documents/samples` | Load bundled sample academic PDFs |
| `GET` | `/api/documents` | List documents with collection/status filters |
| `GET` | `/api/documents/{document_id}` | Get document metadata and indexing status |
| `GET` | `/api/documents/{document_id}/preview` | Inspect cleaned extracted pages |
| `POST` | `/api/documents/{document_id}/reindex` | Re-chunk and re-embed a document |
| `DELETE` | `/api/documents/{document_id}` | Delete document from DB, disk, and ChromaDB |
| `POST` | `/api/chat` | Grounded RAG Q&A with advanced retrieval flags & citations |
| `GET` | `/api/chat/history` | Retrieve saved chat sessions and turns |
| `POST` | `/api/research/summarize` | 8-section structured summary with citations |
| `POST` | `/api/research/compare` | Multi-paper comparison matrix (facts vs AI synthesis) |
| `POST` | `/api/evaluation/run` | Execute benchmark evaluation and store metrics |
| `GET` | `/api/evaluation/results` | Retrieve evaluation run history |
