# AI Accounting Assistant

An agentic AI double-entry accounting system that automates bookkeeping from financial documents. Users upload images, PDFs, or spreadsheets of bills, invoices, receipts, cheques, bank statements, or expense lists; a LangGraph pipeline classifies the document, extracts structured fields via Groq vision models, cross-checks key figures with local CPU OCR, runs deterministic accounting validators, selects ledger accounts using `pgvector` retrieval memory, and either auto-posts balanced double-entry records or routes uncertain items to an interactive human review screen that powers live income/expense charts and a trial balance.

---

## Key Features & Architecture Principles

- **LLM for Perception & Judgment Only:** Vision/text LLMs read documents, classify document types, and suggest chart-of-accounts mappings. Every monetary calculation, tax check, GSTIN validation, duplicate check, and debit/credit balancing runs in deterministic Python (`Decimal`) and PostgreSQL (`NUMERIC(14,2)`).
- **Database-Enforced Double-Entry Integrity:** Every posted transaction writes balanced debit and credit lines verified by a deferred PostgreSQL constraint trigger (`trg_entry_balanced` in [`docs/schema.sql`](docs/schema.sql)).
- **CPU-Only Local ML + Hosted Inference:** Embeddings (`all-MiniLM-L6-v2` via `sentence-transformers`) and cross-check OCR (`RapidOCR` via `onnxruntime`) run on CPU, while vision/text reasoning calls Groq APIs configured solely via environment variables (`GROQ_VISION_MODEL`, `GROQ_TEXT_MODEL`).
- **Multi-Tenant Isolation (`org_id`):** Every business table (`accounts`, `documents`, `transactions`, `journal_entries`, `corrections`, `memory_examples`) and API endpoint is strictly scoped to the authenticated organization.
- **Full Pipeline Observability:** Every pipeline stage writes a trace row (`agent_events`) recording inputs, outputs, token usage, latency, and errors, and LLM responses are cached by `(file sha256, prompt_version, model)`.
- **Feedback & Continuous Improvement:** Human edits made during document review are recorded in `corrections` and embedded into `memory_examples` (`pgvector` HNSW cosine index) to improve future account mapping on similar vendors and descriptions.

---

## End-to-End System Workflow

```mermaid
flowchart LR
    A["1. Select / Drop File<br/>PNG, JPG, PDF, CSV, XLSX"] --> B["2. Upload & Deduplicate<br/>SHA-256 + Org Storage"]
    B --> C["3. Preprocess & Batch<br/>Deskew, EXIF, PDF Split <=3p"]
    C --> D["4. LangGraph AI Pipeline<br/>Classify -> Extract -> OCR -> Validate -> Map"]
    D --> E{"5. Confidence &<br/>Validator Gate"}
    E -->|"Pass & >= 0.85<br/>(Invoices/Receipts)"| F["Auto-Post Ledger<br/>status = approved"]
    E -->|"Fail / Low Conf /<br/>Cheques / Multi-Row"| G["6. Manual Review Screen<br/>Zoom, Edit Fields & Lines"]
    G -->|"Approve"| H["Post + Save Corrections<br/>& pgvector Memory"]
    G -->|"Reject"| I["Mark Rejected"]
    F --> J["7. Live Dashboard & Ledger<br/>Income/Expense Graphs & Trial Balance"]
    H --> J
```

### Step-by-Step Process

1. **Upload & Deduplication (`/upload` → `POST /documents`)**
   - Drag and drop or browse multiple files (`PNG`, `JPG`, `PDF` up to 15 MB, plus `CSV` and `XLSX` spreadsheets).
   - For cheques, users can optionally specify whether the cheque is **Issued (`sent`)**, **Deposited (`received`)**, or **Ask on review**.
   - Files are hashed (`SHA-256`) per organization, saved under `STORAGE_DIR/{org_id}/{sha256}/`, and deduplicated against existing non-rejected uploads.
   - The UI immediately triggers `POST /documents/{id}/process` and polls `GET /documents/{id}` every 1.5s to display live status updates (`uploading` → `uploaded` → `processing` → `approved` / `needs_review` / `rejected` / `failed`).

2. **Preprocessing & Tabular Parsing (`services/preprocess.py`, `services/tabular.py`)**
   - PDFs are rendered page-by-page with `pdf2image` (batched to at most 3 pages per LLM call).
   - Images undergo EXIF orientation correction, auto-deskewing, longest-side resizing (`MAX_IMAGE_SIDE`, default `1600 px`), and JPEG normalization before vision inference.
   - `CSV` and `XLSX` files are parsed directly with `pandas`, using the text LLM only to map spreadsheet column headers to date, description, debit/credit, or amount/direction fields.

3. **LangGraph Agentic Pipeline (`backend/app/agents/graph.py`)**
   - **`intake_check`:** Verifies storage pages/files are ready.
   - **`classify` (`GROQ_VISION_MODEL`):** Identifies the document type (`invoice`, `receipt`, `cheque`, `bank_statement`, `expense_list`, or `unknown`) with a strict Pydantic schema (`Classification`).
   - **`extract` (`GROQ_VISION_MODEL`):** Extracts structured fields using type-specific Pydantic schemas (`InvoiceOrReceipt`, `Cheque`, `BankStatement`, `ExpenseList`), retrying invalid JSON up to 2 times and flagging unreadable items in `uncertain_fields`.
   - **`ocr_crosscheck` (`services/ocr.py`):** Runs `RapidOCRProvider` on the processed images to extract text lines and bounding boxes for deterministic verification.
   - **`validate` (`validators/`):** Runs rule checks without LLM calls:
     - `totals` & `tax_split`: Verifies `line_items` → `subtotal`, `cgst + sgst + igst == total_tax`, and `subtotal + total_tax == total_amount` using `Decimal`.
     - `date_valid`: Checks date parsing, future-date bounds, and lookback window against `reference_date`.
     - `gstin`: Validates 15-character format, Indian state code, and GSTIN check digit.
     - `cheque_amount_match` & `cheque_validity`: Converts Indian currency words (`lakh`, `crore`, `rupees`, `paise`, `only`) to `Decimal` to compare against figures, and enforces cheque staleness/post-date limits.
     - `running_balance`: Verifies row-to-row balance consistency on bank statements.
     - `ocr_agreement` & `duplicate`: Fuzzy-matches key amounts/dates/IDs against RapidOCR output (`rapidfuzz`) and checks for already-posted duplicates (`org_id`, counterparty, amount, date, or invoice number).
   - **`map` (`agents/mapper.py` + `services/memory.py`):** Embeds `counterparty + description + direction` using `all-MiniLM-L6-v2`, retrieves the top-$k$ similar past approved entries via `pgvector` cosine distance, and asks `GROQ_TEXT_MODEL` to select valid chart-of-accounts codes while Python constructs exact balanced debit/credit lines (`default_entry()`), including GST Input/Output splits.
   - **`confidence_gate`:** Computes deterministic `overall_confidence` from classifier confidence, share of passed validators, OCR agreement score, and count of `uncertain_fields`.

4. **Auto-Post vs. Manual Review (`/review` & `/review/[id]`)**
   - **Auto-Post (`approved`):** If all validators pass, `overall_confidence >= AUTO_POST_THRESHOLD` (default `0.85`), and the document is not subject to mandatory review, the pipeline posts the transaction and double-entry journal lines automatically (`source = 'auto'`).
   - **Manual Review Queue (`/review` → `/review/[id]`):** Documents below threshold, with validator failures or uncertain fields, cheques (mandatory review policy), and multi-row statements/expense lists/spreadsheets enter `needs_review`.
   - **Interactive Review Workspace (`/review/[id]`):**
     - **Zoomable Document Viewer (left):** Inspect multi-page uploads with `ZoomIn` / `ZoomOut` and page navigation.
     - **Flagged Extracted Fields (right):** Edit extracted values; any field marked uncertain, failing validation, or disagreeing with OCR is visually highlighted with the exact reason.
     - **Validation Checklist:** Pass/fail badges and detailed check diagnostics.
     - **Proposed Journal Lines Editor:** Live balanced debit/credit editor with chart-of-accounts dropdowns, add/remove line controls, and balance verification (plus per-row review/approve/reject controls for statements, expense lists, and spreadsheets).
     - **Collapsible Agent Trace Panel:** Inspect every LangGraph node's status, duration, token count, and summary output.
     - **Approve (`POST /documents/{id}/approve`) or Reject (`POST /documents/{id}/reject`):** Approving posts the balanced journal entry (`source = 'reviewed'`), stores field/mapping edits in `corrections`, and indexes the entry into `memory_examples` so future uploads from similar vendors auto-map better.

5. **Dynamic Income/Expense Graphs, Trial Balance & Ledger (`/dashboard`, `/ledger`)**
   - **Financial Dashboard (`/dashboard` → `GET /reports/summary`):** Displays live KPIs (**Total Income**, **Total Expenses**, **Net Position**, **Needs Review** count), interactive **Recharts** visualizations (**Monthly Income vs Expense** bar chart and **Category Breakdown** chart), and a live **Trial Balance** table across all posted accounts.
   - **Transactions & Double-Entry Ledger (`/ledger` → `GET /transactions`, `GET /ledger`):** Filter posted or draft transactions by date range, category, direction (`received` / `sent`), and status (`draft` / `posted` / `void`), or switch to the account-wise general ledger tab.

---

## Tech Stack

- **Backend:** Python 3.11+, FastAPI, SQLAlchemy 2.0, Alembic, Pydantic v2, psycopg 3
- **Agent Orchestration:** LangGraph
- **LLM Inference:** Groq SDK (`GROQ_VISION_MODEL` for classification & extraction, `GROQ_TEXT_MODEL` for accounting mapping & spreadsheet column mapping)
- **Database & Vector Search:** PostgreSQL 16 + `pgvector`
- **Local CPU OCR & Embeddings:** `rapidocr-onnxruntime`, `opencv-python-headless`, `pdf2image`, `sentence-transformers` (`all-MiniLM-L6-v2`)
- **Frontend:** Next.js 15 (App Router), React 19, TypeScript, Tailwind CSS v4, Recharts, Lucide React
- **Testing:** `pytest`, `httpx`

---

## Prerequisites (Windows)

- **Python 3.11 or 3.12** (Python 3.12 recommended for ML/OCR wheel compatibility)
- **Node.js 20+ & npm** (for the Next.js frontend)
- **Docker Desktop for Windows** (or local PostgreSQL 16 with `pgvector`)
- **Poppler for Windows** (required by `pdf2image` for multi-page PDF rendering; add its `bin` folder to `PATH`)

---

## Quick Start (Windows PowerShell)

### 1. Configure Environment Variables

Copy `.env.example` to `.env` in the repository root and fill in your credentials (`DATABASE_URL`, `GROQ_API_KEY`, active `GROQ_VISION_MODEL` and `GROQ_TEXT_MODEL`, and `JWT_SECRET_KEY`):

```powershell
Copy-Item .env.example .env
```

> **Note:** For local development without manual login prompts on every visit, you can add `ALLOW_AUTO_LOGIN=true` to your gitignored `.env` (it defaults to `False` and is restricted to `localhost`).

### 2. Start PostgreSQL 16 + `pgvector`

```powershell
docker compose up -d
docker compose ps
```

Wait until the `postgres` service reports `(healthy)`.

### 3. Install Backend Dependencies, Migrate & Seed Database

From the repository root:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
alembic upgrade head
python -m app.db.seed
```

`app.db.seed` idempotently creates the demo organization (`Demo India Pvt Ltd`), demo user (`demo@accounting.local`), and the 18-account Indian Chart of Accounts (Cash, Bank, AR/AP, GST Input/Output, Sales Revenue, expense categories, and Owner's Capital).

### 4. Start the FastAPI Backend (`http://127.0.0.1:8000`)

From `backend/` (with `.venv` activated):

```powershell
uvicorn app.main:app --reload
```

Verify the health endpoint in another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

### 5. Install & Start the Next.js Frontend (`http://localhost:3000`)

In a second terminal from the repository root:

```powershell
cd frontend
npm install
npm run dev
```

Open **`http://localhost:3000`** in your browser. If `ALLOW_AUTO_LOGIN=true` is enabled on localhost, you go straight to `/dashboard`; otherwise sign in at `/login`.

### 6. Run Backend Tests

From `backend/` (requires running PostgreSQL for DB integration tests; live Groq integration test is skipped unless `GROQ_API_KEY` is configured):

```powershell
pytest -v -k "not test_live_groq_invoice_extraction"
```

---

## REST API Overview

All business endpoints require JWT auth and enforce `org_id` tenant isolation:

- `GET /health` — Service health status
- `POST /auth/login` & `POST /auth/auto` — Email/password JWT login and localhost dev-only auto-login
- `POST /documents` & `POST /documents/{id}/process` — Upload files (`PNG`/`JPG`/`PDF`/`CSV`/`XLSX`) and trigger background LangGraph pipeline processing
- `GET /documents`, `GET /documents/{id}`, `GET /documents/{id}/image` — List queue, inspect extraction/validation/trace details, and stream page images
- `POST /documents/{id}/approve`, `POST /documents/{id}/reject` — Approve/post entries (with edits logged to `corrections` + `memory_examples`) or reject documents
- `POST /documents/{id}/rows/{transaction_id}/approve`, `.../reject` — Per-row approval/rejection for bank statements, expense lists, CSV, and XLSX uploads
- `GET /accounts`, `POST /accounts` — List and manage the organization's chart of accounts
- `GET /transactions`, `GET /ledger`, `GET /reports/summary` — Query filtered transactions, double-entry general ledger, monthly income/expense series, category totals, and trial balance

---

## Evaluation & Diagnostics CLI

- **Ablation & Variant Evaluation Harness (`backend/app/eval/run.py`):**
  ```powershell
  cd backend
  python -m app.eval.run --variant full_agent --split test --learning-curve
  ```
  Supported `--variant` options: `baseline_single_shot`, `vlm_validators`, `vlm_validators_ocr`, `full_agent`, `classical`, `all`.

- **Stage-by-Stage Pipeline Diagnostics (`backend/diagnostics/`):**
  ```powershell
  cd backend
  python -m diagnostics.run --samples diagnostics/samples --out diagnostics/out --experiments none --reference-date 2026-12-17
  ```
  Captures per-stage outputs, scrubbed traces, RapidOCR coverage, token/latency metrics, failure taxonomy (`A–K`), and generates [`docs/DIAGNOSIS.md`](docs/DIAGNOSIS.md).

---

## Project Structure

```text
.
├── AGENTS.md
├── README.md
├── docker-compose.yml
├── .env.example
├── .gitignore
├── docs/
│   ├── schema.sql                # PostgreSQL 16 + pgvector schema & trg_entry_balanced trigger
│   └── DIAGNOSIS.md              # Pipeline diagnostics report
├── frontend/                     # Next.js App Router + TypeScript + Tailwind + Recharts UI
│   └── src/
│       ├── app/
│       │   ├── dashboard/        # Dynamic Income vs Expense graphs, KPIs, Trial Balance
│       │   ├── upload/           # Multi-file drag & drop upload + live polling status
│       │   ├── review/           # Queue + [id] side-by-side manual review screen
│       │   ├── ledger/           # Filterable transactions & general ledger views
│       │   └── login/            # Email/password authentication
│       ├── components/           # Shared AppShell navigation
│       └── lib/api.ts            # Typed backend REST API client
└── backend/
    ├── pyproject.toml
    ├── alembic/                  # Database migrations
    ├── app/
    │   ├── main.py               # FastAPI entrypoint & CORS configuration
    │   ├── api/                  # REST routers (auth, documents, accounts, ledger/reports)
    │   ├── agents/               # LangGraph orchestrator, classifier, extractor, mapper
    │   ├── core/                 # Config, security (JWT), digit/PII scrubber
    │   ├── db/                   # Session management & seed_demo_data
    │   ├── eval/                 # Variant evaluation harness, metrics, learning curve
    │   ├── models/               # SQLAlchemy 2.0 ORM entities & enums
    │   ├── prompts/              # Versioned classification, extraction, mapping prompts
    │   ├── schemas/              # Strict Pydantic v2 schemas
    │   ├── services/             # Groq LLM client, preprocessing, OCR, embeddings, pgvector memory, ledger
    │   └── validators/           # Deterministic math, GSTIN, cheque words/dates, OCR, duplicate validators
    ├── diagnostics/              # Stage-by-stage diagnostic runner, failure taxonomy, synthetic generator
    └── tests/                    # pytest test suite
