# AI Accounting Assistant

MSc Data Science research project: an agentic AI pipeline that classifies uploaded financial documents (invoices, receipts, cheques, bank statements, expense lists), extracts structured fields, cross-checks them with OCR and deterministic validators, maps them to double-entry journal records, and routes low-confidence items for human review.

## Prerequisites (Windows)

- **Python 3.11 or 3.12** (Python 3.12 recommended for ML/OCR wheel compatibility)
- **Docker Desktop for Windows** (with Docker Compose v2)
- **Poppler for Windows** (needed later by `pdf2image` for PDF rendering; add its `bin` folder to `PATH`)

## Setup Steps (Windows PowerShell)

### 1. Configure environment variables

Copy `.env.example` to `.env` in the repository root and set your `GROQ_API_KEY` and model names:

```powershell
Copy-Item .env.example .env
```

### 2. Start PostgreSQL 16 + pgvector

From the repository root:

```powershell
docker compose up -d
docker compose ps
```

Wait until the `postgres` service reports `(healthy)`.

### 3. Create Python virtual environment and install backend dependencies

From the repository root:

```powershell
cd backend
py -3.12 -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
pip install -e ".[dev]"
```

### 4. Run the FastAPI server

From the `backend` directory (with `.venv` activated):

```powershell
uvicorn app.main:app --reload
```

Verify the health endpoint in another PowerShell window:

```powershell
Invoke-RestMethod http://127.0.0.1:8000/health
```

Expected response: `status : ok` (`{"status":"ok"}`).

### 5. Run tests

From the `backend` directory:

```powershell
pytest
```

## Project Structure

```text
.
├── AGENTS.md
├── docker-compose.yml
├── .env.example
├── .gitignore
├── docs/
│   └── schema.sql
├── frontend/
└── backend/
    ├── pyproject.toml
    ├── app/
    │   ├── main.py
    │   ├── api/
    │   ├── agents/
    │   ├── core/
    │   │   └── config.py
    │   ├── db/
    │   ├── models/
    │   ├── schemas/
    │   ├── services/
    │   ├── validators/
    │   └── prompts/
    └── tests/
        └── test_health.py
```
