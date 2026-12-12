CREATE EXTENSION IF NOT EXISTS vector;
CREATE EXTENSION IF NOT EXISTS pgcrypto;

CREATE TYPE account_type  AS ENUM ('asset','liability','equity','income','expense');
CREATE TYPE doc_type      AS ENUM ('invoice','receipt','cheque','bank_statement','expense_list','unknown');
CREATE TYPE doc_status    AS ENUM ('uploaded','processing','needs_review','approved','rejected','failed');
CREATE TYPE txn_direction AS ENUM ('received','sent');
CREATE TYPE txn_status    AS ENUM ('draft','posted','void');

CREATE TABLE organizations (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name TEXT NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE users (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  email TEXT NOT NULL UNIQUE,
  password_hash TEXT NOT NULL,
  name TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Chart of accounts
CREATE TABLE accounts (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  code TEXT NOT NULL,
  name TEXT NOT NULL,
  type account_type NOT NULL,
  parent_id UUID REFERENCES accounts(id),
  is_active BOOLEAN NOT NULL DEFAULT true,
  UNIQUE (org_id, code)
);

CREATE TABLE documents (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  uploaded_by UUID REFERENCES users(id),
  file_path TEXT NOT NULL,
  original_filename TEXT,
  mime_type TEXT,
  sha256 CHAR(64) NOT NULL,
  page_count INT NOT NULL DEFAULT 1,
  doc_type doc_type NOT NULL DEFAULT 'unknown',
  doc_type_confidence NUMERIC(4,3),
  status doc_status NOT NULL DEFAULT 'uploaded',
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (org_id, sha256)
);

-- One row per extraction attempt (kept for versioning and evaluation)
CREATE TABLE extractions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
  version INT NOT NULL DEFAULT 1,
  fields JSONB NOT NULL,              -- normalised extracted fields
  raw_llm_output JSONB,
  ocr_text TEXT,
  ocr_json JSONB,
  uncertain_fields JSONB,             -- fields the model flagged as unreadable
  validation_results JSONB,           -- list of {check, passed, detail}
  overall_confidence NUMERIC(4,3),
  model_name TEXT,
  prompt_version TEXT,
  tokens_in INT, tokens_out INT, latency_ms INT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
  UNIQUE (document_id, version)
);

-- Business-level money movement
CREATE TABLE transactions (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  document_id UUID REFERENCES documents(id),
  extraction_id UUID REFERENCES extractions(id),
  txn_date DATE NOT NULL,
  description TEXT,
  counterparty TEXT,
  direction txn_direction NOT NULL,
  amount NUMERIC(14,2) NOT NULL CHECK (amount > 0),
  currency CHAR(3) NOT NULL DEFAULT 'INR',
  category TEXT,
  status txn_status NOT NULL DEFAULT 'draft',
  source TEXT NOT NULL CHECK (source IN ('auto','reviewed','manual')),
  confidence NUMERIC(4,3),
  created_by UUID REFERENCES users(id),
  approved_by UUID REFERENCES users(id),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE journal_entries (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  transaction_id UUID NOT NULL REFERENCES transactions(id) ON DELETE CASCADE,
  entry_date DATE NOT NULL,
  memo TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

CREATE TABLE journal_lines (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  journal_entry_id UUID NOT NULL REFERENCES journal_entries(id) ON DELETE CASCADE,
  account_id UUID NOT NULL REFERENCES accounts(id),
  debit  NUMERIC(14,2) NOT NULL DEFAULT 0 CHECK (debit  >= 0),
  credit NUMERIC(14,2) NOT NULL DEFAULT 0 CHECK (credit >= 0),
  CHECK (NOT (debit > 0 AND credit > 0)),
  CHECK (debit > 0 OR credit > 0)
);

-- Enforce balanced entries at commit time
CREATE OR REPLACE FUNCTION check_entry_balanced() RETURNS trigger AS $$
DECLARE d NUMERIC; c NUMERIC; eid UUID;
BEGIN
  eid := COALESCE(NEW.journal_entry_id, OLD.journal_entry_id);
  SELECT COALESCE(SUM(debit),0), COALESCE(SUM(credit),0) INTO d, c
    FROM journal_lines WHERE journal_entry_id = eid;
  IF d <> c THEN
    RAISE EXCEPTION 'Journal entry % unbalanced (debit %, credit %)', eid, d, c;
  END IF;
  RETURN NULL;
END; $$ LANGUAGE plpgsql;

CREATE CONSTRAINT TRIGGER trg_entry_balanced
  AFTER INSERT OR UPDATE OR DELETE ON journal_lines
  DEFERRABLE INITIALLY DEFERRED
  FOR EACH ROW EXECUTE FUNCTION check_entry_balanced();

-- User corrections (feedback loop + evaluation data)
CREATE TABLE corrections (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  extraction_id UUID NOT NULL REFERENCES extractions(id),
  field_path TEXT NOT NULL,
  original_value JSONB,
  corrected_value JSONB,
  corrected_by UUID REFERENCES users(id),
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Retrieval memory for the accounting mapper
CREATE TABLE memory_examples (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  org_id UUID NOT NULL REFERENCES organizations(id),
  source_transaction_id UUID REFERENCES transactions(id) ON DELETE SET NULL,
  counterparty TEXT,
  description TEXT,
  direction txn_direction NOT NULL,
  amount NUMERIC(14,2),
  category TEXT,
  debit_account_id UUID REFERENCES accounts(id),
  credit_account_id UUID REFERENCES accounts(id),
  embedding vector(384) NOT NULL,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE INDEX ON memory_examples USING hnsw (embedding vector_cosine_ops);

-- Pipeline trace (explainability + research metrics)
CREATE TABLE agent_events (
  id BIGSERIAL PRIMARY KEY,
  document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
  node TEXT NOT NULL,
  status TEXT NOT NULL,               -- ok | retry | error | skipped
  input_summary JSONB,
  output_summary JSONB,
  tokens_in INT, tokens_out INT, duration_ms INT,
  error TEXT,
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);

-- Evaluation harness (research)
CREATE TABLE eval_samples (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name TEXT NOT NULL,
  doc_type doc_type NOT NULL,
  file_path TEXT NOT NULL,
  ground_truth JSONB NOT NULL,        -- true fields + true journal lines
  split TEXT NOT NULL CHECK (split IN ('dev','test'))
);
CREATE TABLE eval_runs (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  name TEXT NOT NULL,
  config JSONB NOT NULL,              -- which pipeline variant / flags / model
  created_at TIMESTAMPTZ NOT NULL DEFAULT now()
);
CREATE TABLE eval_results (
  id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
  run_id UUID NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
  sample_id UUID NOT NULL REFERENCES eval_samples(id),
  predicted JSONB,
  metrics JSONB,
  cost_usd NUMERIC(10,5),
  latency_ms INT
);

CREATE INDEX ON documents (org_id, status);
CREATE INDEX ON transactions (org_id, txn_date);
CREATE INDEX ON agent_events (document_id, created_at);
