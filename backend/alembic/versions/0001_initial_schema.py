"""Initial database schema matching docs/schema.sql

Revision ID: 0001_initial_schema
Revises:
Create Date: 2026-12-12 21:20:00.000000

"""

from collections.abc import Sequence

from alembic import op

revision: str = "0001_initial_schema"
down_revision: str | Sequence[str] | None = None
branch_labels: str | Sequence[str] | None = None
depends_on: str | Sequence[str] | None = None


def upgrade() -> None:
    op.execute("CREATE EXTENSION IF NOT EXISTS vector;")
    op.execute("CREATE EXTENSION IF NOT EXISTS pgcrypto;")

    op.execute(
        "CREATE TYPE account_type AS ENUM ('asset','liability','equity','income','expense');"
    )
    op.execute(
        "CREATE TYPE doc_type AS ENUM ('invoice','receipt','cheque','bank_statement','expense_list','unknown');"
    )
    op.execute(
        "CREATE TYPE doc_status AS ENUM ('uploaded','processing','needs_review','approved','rejected','failed');"
    )
    op.execute("CREATE TYPE txn_direction AS ENUM ('received','sent');")
    op.execute("CREATE TYPE txn_status AS ENUM ('draft','posted','void');")

    op.execute(
        """
        CREATE TABLE organizations (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          name TEXT NOT NULL,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    op.execute(
        """
        CREATE TABLE users (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          org_id UUID NOT NULL REFERENCES organizations(id),
          email TEXT NOT NULL UNIQUE,
          password_hash TEXT NOT NULL,
          name TEXT,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    op.execute(
        """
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
        """
    )

    op.execute(
        """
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
        """
    )

    op.execute(
        """
        CREATE TABLE extractions (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          document_id UUID NOT NULL REFERENCES documents(id) ON DELETE CASCADE,
          version INT NOT NULL DEFAULT 1,
          fields JSONB NOT NULL,
          raw_llm_output JSONB,
          ocr_text TEXT,
          ocr_json JSONB,
          uncertain_fields JSONB,
          validation_results JSONB,
          overall_confidence NUMERIC(4,3),
          model_name TEXT,
          prompt_version TEXT,
          tokens_in INT, tokens_out INT, latency_ms INT,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now(),
          UNIQUE (document_id, version)
        );
        """
    )

    op.execute(
        """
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
        """
    )

    op.execute(
        """
        CREATE TABLE journal_entries (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          org_id UUID NOT NULL REFERENCES organizations(id),
          transaction_id UUID NOT NULL REFERENCES transactions(id) ON DELETE CASCADE,
          entry_date DATE NOT NULL,
          memo TEXT,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    op.execute(
        """
        CREATE TABLE journal_lines (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          journal_entry_id UUID NOT NULL REFERENCES journal_entries(id) ON DELETE CASCADE,
          account_id UUID NOT NULL REFERENCES accounts(id),
          debit  NUMERIC(14,2) NOT NULL DEFAULT 0 CHECK (debit  >= 0),
          credit NUMERIC(14,2) NOT NULL DEFAULT 0 CHECK (credit >= 0),
          CHECK (NOT (debit > 0 AND credit > 0)),
          CHECK (debit > 0 OR credit > 0)
        );
        """
    )

    op.execute(
        """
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
        """
    )

    op.execute(
        """
        CREATE CONSTRAINT TRIGGER trg_entry_balanced
          AFTER INSERT OR UPDATE OR DELETE ON journal_lines
          DEFERRABLE INITIALLY DEFERRED
          FOR EACH ROW EXECUTE FUNCTION check_entry_balanced();
        """
    )

    op.execute(
        """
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
        """
    )

    op.execute(
        """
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
        """
    )
    op.execute(
        "CREATE INDEX memory_examples_embedding_idx ON memory_examples USING hnsw (embedding vector_cosine_ops);"
    )

    op.execute(
        """
        CREATE TABLE agent_events (
          id BIGSERIAL PRIMARY KEY,
          document_id UUID REFERENCES documents(id) ON DELETE CASCADE,
          node TEXT NOT NULL,
          status TEXT NOT NULL,
          input_summary JSONB,
          output_summary JSONB,
          tokens_in INT, tokens_out INT, duration_ms INT,
          error TEXT,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    op.execute(
        """
        CREATE TABLE eval_samples (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          name TEXT NOT NULL,
          doc_type doc_type NOT NULL,
          file_path TEXT NOT NULL,
          ground_truth JSONB NOT NULL,
          split TEXT NOT NULL CHECK (split IN ('dev','test'))
        );
        """
    )

    op.execute(
        """
        CREATE TABLE eval_runs (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          name TEXT NOT NULL,
          config JSONB NOT NULL,
          created_at TIMESTAMPTZ NOT NULL DEFAULT now()
        );
        """
    )

    op.execute(
        """
        CREATE TABLE eval_results (
          id UUID PRIMARY KEY DEFAULT gen_random_uuid(),
          run_id UUID NOT NULL REFERENCES eval_runs(id) ON DELETE CASCADE,
          sample_id UUID NOT NULL REFERENCES eval_samples(id),
          predicted JSONB,
          metrics JSONB,
          cost_usd NUMERIC(10,5),
          latency_ms INT
        );
        """
    )

    op.execute("CREATE INDEX documents_org_id_status_idx ON documents (org_id, status);")
    op.execute("CREATE INDEX transactions_org_id_txn_date_idx ON transactions (org_id, txn_date);")
    op.execute("CREATE INDEX agent_events_document_id_created_at_idx ON agent_events (document_id, created_at);")


def downgrade() -> None:
    op.execute("DROP TRIGGER IF EXISTS trg_entry_balanced ON journal_lines;")
    op.execute("DROP FUNCTION IF EXISTS check_entry_balanced();")

    op.execute("DROP TABLE IF EXISTS eval_results;")
    op.execute("DROP TABLE IF EXISTS eval_runs;")
    op.execute("DROP TABLE IF EXISTS eval_samples;")
    op.execute("DROP TABLE IF EXISTS agent_events;")
    op.execute("DROP TABLE IF EXISTS memory_examples;")
    op.execute("DROP TABLE IF EXISTS corrections;")
    op.execute("DROP TABLE IF EXISTS journal_lines;")
    op.execute("DROP TABLE IF EXISTS journal_entries;")
    op.execute("DROP TABLE IF EXISTS transactions;")
    op.execute("DROP TABLE IF EXISTS extractions;")
    op.execute("DROP TABLE IF EXISTS documents;")
    op.execute("DROP TABLE IF EXISTS accounts;")
    op.execute("DROP TABLE IF EXISTS users;")
    op.execute("DROP TABLE IF EXISTS organizations;")

    op.execute("DROP TYPE IF EXISTS txn_status;")
    op.execute("DROP TYPE IF EXISTS txn_direction;")
    op.execute("DROP TYPE IF EXISTS doc_status;")
    op.execute("DROP TYPE IF EXISTS doc_type;")
    op.execute("DROP TYPE IF EXISTS account_type;")
