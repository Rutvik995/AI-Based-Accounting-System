from __future__ import annotations

import json
import math
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, select

from app.agents.mapper import map_extraction_to_entry
from app.core.config import settings
from app.db.seed import seed_chart_of_accounts
from app.db.session import SessionLocal
from app.models.entities import (
    Account,
    AgentEvent,
    Document,
    Extraction,
    MemoryExample,
    Organization,
    Transaction,
)
from app.models.enums import DocStatus, DocType, TxnDirection, TxnStatus
from app.services.embeddings import (
    EMBEDDING_DIM,
    EmbeddingService,
    build_memory_text,
    get_embedding_service,
)
from app.services.ledger import default_entry, post_transaction
from app.services.llm import GroqLLMService, LLMCache
from app.services.memory import add_example, add_example_from_transaction, search_similar


def _make_completion(content: str, prompt_tokens: int = 110, completion_tokens: int = 40) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class MockTextGroqClient:
    def __init__(self, responses: list[str]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Unexpected extra Groq call")
        return _make_completion(self._responses.pop(0))


def test_embedding_service_unit_and_real_cpu() -> None:
    text = build_memory_text(
        counterparty="Acme Supplies",
        description="Printer paper",
        direction=TxnDirection.SENT,
    )
    assert text == "Acme Supplies | Printer paper | sent"

    fake_model = SimpleNamespace(
        encode=lambda texts, **_kw: [[3.0, 4.0] + [0.0] * (EMBEDDING_DIM - 2) for _ in texts]
    )
    fake_svc = EmbeddingService(model=fake_model)
    vec = fake_svc.embed_text(text)
    assert len(vec) == EMBEDDING_DIM
    assert vec[0] == pytest.approx(0.6)
    assert vec[1] == pytest.approx(0.8)

    # Real CPU all-MiniLM-L6-v2 singleton check
    svc1 = get_embedding_service()
    svc2 = get_embedding_service()
    assert svc1 is svc2

    v_paper = svc1.embed_text("Acme Supplies | Printer paper and toner | sent")
    v_stationery = svc1.embed_text("Office stationery purchase | sent")
    v_salary = svc1.embed_text("Monthly staff payroll transfer | sent")

    assert len(v_paper) == EMBEDDING_DIM
    norm = math.sqrt(sum(x * x for x in v_paper))
    assert norm == pytest.approx(1.0, abs=1e-4)

    sim_close = sum(a * b for a, b in zip(v_paper, v_stationery))
    sim_far = sum(a * b for a, b in zip(v_paper, v_salary))
    assert sim_close > sim_far


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


@pytest.fixture()
def two_orgs_with_coa(db_migrated: None):
    with SessionLocal() as db:
        with db.begin():
            org_a = Organization(name=f"Mapper Org A {uuid.uuid4()}")
            org_b = Organization(name=f"Mapper Org B {uuid.uuid4()}")
            db.add_all([org_a, org_b])
            db.flush()
            accounts_a = seed_chart_of_accounts(db, org_a.id)
            accounts_b = seed_chart_of_accounts(db, org_b.id)
            org_a_id, org_b_id = org_a.id, org_b.id
            acc_a_ids = {name: acc.id for name, acc in accounts_a.items()}
            acc_b_ids = {name: acc.id for name, acc in accounts_b.items()}

    try:
        yield org_a_id, acc_a_ids, org_b_id, acc_b_ids
    finally:
        with SessionLocal() as db:
            with db.begin():
                db.execute(
                    delete(MemoryExample).where(MemoryExample.org_id.in_([org_a_id, org_b_id]))
                )
                db.execute(
                    delete(Transaction).where(Transaction.org_id.in_([org_a_id, org_b_id]))
                )
                db.execute(
                    delete(Document).where(Document.org_id.in_([org_a_id, org_b_id]))
                )
                db.execute(delete(Account).where(Account.org_id.in_([org_a_id, org_b_id])))
                db.execute(
                    delete(Organization).where(Organization.id.in_([org_a_id, org_b_id]))
                )


def test_memory_add_and_pgvector_search_scoped_by_org(two_orgs_with_coa) -> None:
    org_a_id, acc_a_ids, org_b_id, acc_b_ids = two_orgs_with_coa
    embedder = get_embedding_service()

    with SessionLocal() as db:
        with db.begin():
            # Cross-org account rejected
            with pytest.raises(ValueError, match="target organization"):
                add_example(
                    db,
                    org_a_id,
                    counterparty="Test",
                    description="Bad",
                    direction="sent",
                    debit_account_id=acc_b_ids["Rent"],
                    credit_account_id=acc_a_ids["Bank"],
                    embedder=embedder,
                )

            ex1 = add_example(
                db,
                org_a_id,
                counterparty="Acme Stationery Ltd",
                description="A4 printer paper and pens",
                direction="sent",
                debit_account_id=acc_a_ids["Office Supplies"],
                credit_account_id=acc_a_ids["Bank"],
                amount=Decimal("1180.00"),
                category="Office Supplies",
                embedder=embedder,
            )
            add_example(
                db,
                org_a_id,
                counterparty="City Power Corp",
                description="Monthly electricity utility bill",
                direction="sent",
                debit_account_id=acc_a_ids["Utilities"],
                credit_account_id=acc_a_ids["Bank"],
                amount=Decimal("3200.00"),
                category="Utilities",
                embedder=embedder,
            )
            # Org B example must not leak into Org A search
            add_example(
                db,
                org_b_id,
                counterparty="Acme Stationery Ltd",
                description="A4 printer paper and pens",
                direction="sent",
                debit_account_id=acc_b_ids["Office Supplies"],
                credit_account_id=acc_b_ids["Bank"],
                amount=Decimal("500.00"),
                category="Office Supplies",
                embedder=embedder,
            )
            ex1_id = ex1.id

    # Also verify add_example_from_transaction works on a posted transaction
    posted = post_transaction(
        org_a_id,
        {
            "txn_date": date(2026, 12, 10),
            "direction": TxnDirection.SENT,
            "amount": Decimal("15000.00"),
            "description": "Office rent December",
            "counterparty": "Prestige Estates",
            "category": "Rent",
            "status": TxnStatus.POSTED,
            "source": "reviewed",
        },
        default_entry("sent", "Rent", Decimal("15000.00"), accounts_by_name=acc_a_ids),
    )

    with SessionLocal() as db:
        with db.begin():
            add_example_from_transaction(db, posted, embedder=embedder)

        results = search_similar(
            db,
            org_a_id,
            "Acme Stationery Ltd | A4 printer paper | sent",
            k=5,
            embedder=embedder,
        )
        assert len(results) == 3
        assert all(res.example.org_id == org_a_id for res in results)
        assert results[0].example.id == ex1_id
        assert results[0].similarity > 0.90
        assert results[0].debit_account_code == "5500"
        assert results[0].credit_account_code == "1010"


def test_mapper_uses_memory_computes_amounts_and_retries_invalid_code(
    two_orgs_with_coa, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    org_a_id, acc_a_ids, _, _ = two_orgs_with_coa
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-test-model")
    embedder = get_embedding_service()

    with SessionLocal() as db:
        with db.begin():
            add_example(
                db,
                org_a_id,
                counterparty="PaperMart India",
                description="Printer paper and toner",
                direction="sent",
                debit_account_id=acc_a_ids["Office Supplies"],
                credit_account_id=acc_a_ids["Bank"],
                amount=Decimal("1180.00"),
                category="Office Supplies",
                embedder=embedder,
            )

            doc = Document(
                org_id=org_a_id,
                file_path=str(tmp_path / "inv.jpg"),
                sha256="c" * 64,
                doc_type=DocType.INVOICE,
                doc_type_confidence=Decimal("0.940"),
                status=DocStatus.PROCESSING,
            )
            db.add(doc)
            db.flush()

            ext = Extraction(
                document_id=doc.id,
                version=1,
                fields={
                    "vendor_name": "PaperMart India",
                    "invoice_number": "INV-900",
                    "invoice_date": "2026-12-12",
                    "line_items": [{"description": "Printer paper and toner", "amount": 1000.00}],
                    "subtotal": 1000.00,
                    "cgst": 90.00,
                    "sgst": 90.00,
                    "total_tax": 180.00,
                    "total_amount": 1180.00,
                },
            )
            db.add(ext)
            db.flush()

            # First response uses invalid account code '9999' -> triggers 1 retry -> second succeeds with '5500'
            bad_resp = json.dumps(
                {
                    "direction": "sent",
                    "category": "Office Supplies",
                    "primary_account_code": "9999",
                    "payment_account_code": "1010",
                    "tax_account_code": "1200",
                    "reason": "Office stationery purchase",
                }
            )
            good_resp = json.dumps(
                {
                    "direction": "sent",
                    "category": "Office Supplies",
                    "primary_account_code": "5500",
                    "payment_account_code": "1010",
                    "tax_account_code": "1200",
                    "reason": "Office stationery purchase paid via bank",
                }
            )
            mock_client = MockTextGroqClient([bad_resp, good_resp])
            llm = GroqLLMService(client=mock_client, cache=LLMCache(cache_dir=tmp_path / "map_c1"))

            result = map_extraction_to_entry(
                db,
                doc,
                ext,
                llm=llm,
                embedder=embedder,
                similarity_threshold=0.80,
            )

            assert len(mock_client.calls) == 2
            assert mock_client.calls[0]["model"] == "text-test-model"
            # Prompt includes retrieved PaperMart India example
            assert "PaperMart India" in mock_client.calls[0]["messages"][0]["content"]
            assert result.needs_review is False
            assert result.matched_example_id is not None
            assert result.matched_similarity is not None and result.matched_similarity >= 0.80
            assert "PaperMart India" in result.reason

            # Amounts are Python-computed via default_entry (1000 + 180 = 1180)
            assert len(result.lines) == 3
            debits = sum((ln.debit for ln in result.lines), Decimal("0"))
            credits = sum((ln.credit for ln in result.lines), Decimal("0"))
            assert debits == Decimal("1180.00")
            assert credits == Decimal("1180.00")
            assert result.lines[0].account_code == "5500"
            assert result.lines[1].account_code == "1200"
            assert result.lines[2].account_code == "1010"

            map_event = db.scalar(
                select(AgentEvent).where(
                    AgentEvent.document_id == doc.id,
                    AgentEvent.node == "map",
                )
            )
            assert map_event is not None
            assert map_event.status == "retry"
            doc_id = doc.id

    # Verify mapped lines post cleanly to the double-entry ledger
    posted_txn = post_transaction(
        org_a_id,
        {
            "document_id": doc_id,
            "txn_date": date(2026, 12, 12),
            "direction": result.direction,
            "amount": Decimal("1180.00"),
            "counterparty": "PaperMart India",
            "category": result.category,
            "status": TxnStatus.POSTED,
            "source": "auto",
        },
        [
            {"account_id": ln.account_id, "debit": ln.debit, "credit": ln.credit}
            for ln in result.lines
        ],
    )
    assert posted_txn.amount == Decimal("1180.00")


def test_mapper_marks_needs_review_when_retry_also_invalid_code(
    two_orgs_with_coa, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    org_a_id, _, _, _ = two_orgs_with_coa
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-test-model")
    embedder = get_embedding_service()

    bad_resp = json.dumps(
        {
            "direction": "sent",
            "category": "Rent",
            "primary_account_code": "8888",
            "payment_account_code": "1010",
            "reason": "Rent",
        }
    )
    mock_client = MockTextGroqClient([bad_resp, bad_resp])
    llm = GroqLLMService(client=mock_client, cache=LLMCache(cache_dir=tmp_path / "map_c2"))

    with SessionLocal() as db:
        with db.begin():
            doc = Document(
                org_id=org_a_id,
                file_path=str(tmp_path / "rent.jpg"),
                sha256="d" * 64,
                doc_type=DocType.INVOICE,
                status=DocStatus.PROCESSING,
            )
            db.add(doc)
            db.flush()

            ext = Extraction(
                document_id=doc.id,
                version=1,
                fields={"vendor_name": "Landlord", "total_amount": 5000.00},
            )
            db.add(ext)
            db.flush()

            result = map_extraction_to_entry(db, doc, ext, llm=llm, embedder=embedder)
            assert len(mock_client.calls) == 2
            assert result.needs_review is True
            assert result.lines == []
            assert doc.status == DocStatus.NEEDS_REVIEW
