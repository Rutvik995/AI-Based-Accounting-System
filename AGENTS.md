# Project: AI Accounting Assistant (MSc Data Science research project)

## Goal
Users upload images/PDFs of bills, invoices, receipts, cheques, bank statements, or lists of income/expenses. An agentic AI pipeline identifies the document type, extracts fields, validates them, decides the accounting treatment, and creates a double-entry ledger record. Low-confidence results go to a human review screen; corrections improve future results. Every pipeline run is traced so it can be evaluated for a research paper.

## Tech stack
- Backend: Python 3.11+, FastAPI, SQLAlchemy 2.0 + Alembic, Pydantic v2, psycopg 3
- Agents: LangGraph
- LLM: Groq API (official groq Python SDK). Vision model for classification/extraction, text model for accounting mapping. Model names MUST come from env vars GROQ_VISION_MODEL and GROQ_TEXT_MODEL, never hard-coded.
- DB: PostgreSQL 16 + pgvector (via docker-compose). Schema is in docs/schema.sql.
- OCR (cross-check only): RapidOCR (onnxruntime, CPU) behind an OCRProvider interface so it can be swapped for PaddleOCR.
- Embeddings: sentence-transformers all-MiniLM-L6-v2 (384-dim, CPU).
- Frontend: Next.js (App Router) + TypeScript + Tailwind.
- Tests: pytest.

## Hardware constraint
Dev machine: Intel i3, 16 GB RAM, no GPU. No local model training. Everything must run on CPU.

## Architecture principles
1. The LLM does perception and judgment ONLY. All arithmetic, validation, balancing, and deduplication is plain Python/SQL.
2. Never use float for money. Use Decimal in Python and NUMERIC(14,2) in SQL. Default currency INR.
3. All LLM outputs go through strict Pydantic schemas. On invalid output retry up to 2 times, then flag for human review.
4. Every agent node writes a row to agent_events (node, input/output summary, tokens, duration, error).
5. Cache LLM calls by (file sha256, prompt_version, model name).
6. Every business table has org_id; every query is scoped by org_id (multi-tenant isolation).
7. Never auto-post if any validator fails or confidence is below AUTO_POST_THRESHOLD (env, default 0.85).
8. Secrets only in .env (gitignored). Uploads in ./storage (gitignored). Use only anonymised/dummy documents. Never store full account numbers; keep only the last 4 digits.
9. Work in small steps. After each task run the tests and summarise what changed and what is next.

## Folder structure
backend/app/{api,agents,core,db,models,schemas,services,validators,prompts}
backend/tests, frontend/, docs/, docker-compose.yml, .env.example
