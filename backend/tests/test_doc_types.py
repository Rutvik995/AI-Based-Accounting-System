from __future__ import annotations

import hashlib
import io
import json
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pandas as pd
import pytest
from alembic import command
from alembic.config import Config
from PIL import Image, ImageDraw
from sqlalchemy import delete, select

from app.agents.graph import PipelineConfig, run_pipeline
from app.core.config import settings
from app.core.security import hash_password
from app.db.seed import seed_chart_of_accounts
from app.db.session import SessionLocal
from app.main import app
from app.models.entities import (
    Account,
    AgentEvent,
    Document,
    Extraction,
    MemoryExample,
    Organization,
    Transaction,
    User,
)
from app.models.enums import DocStatus, DocType, TxnDirection, TxnStatus
from app.services.embeddings import EMBEDDING_DIM, EmbeddingService
from app.services.ledger import default_entry, post_transaction
from app.services.llm import GroqLLMService, LLMCache
from app.services.ocr import OCRLine, OCRProvider, OCRResult


def _make_png_bytes(label: str) -> bytes:
    img = Image.new("RGB", (700, 400), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 680, 380], outline=(0, 0, 0), width=2)
    draw.text((40, 60), f"SYNTHETIC DOC {label}", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_completion(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=60, completion_tokens=25),
    )


class _MockGroq:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._payloads:
            raise AssertionError("Unexpected extra Groq API call")
        return _make_completion(json.dumps(self._payloads.pop(0)))


class _MockOCR(OCRProvider):
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines
        self.called = 0

    def extract_text(self, image_path: Path) -> OCRResult:
        self.called += 1
        return OCRResult(
            lines=[
                OCRLine(text=line, bbox=[[0, 0], [10, 0], [10, 10], [0, 10]], confidence=0.98)
                for line in self._lines
            ]
        )


def _fake_embedder() -> EmbeddingService:
    def _encode(texts: list[str], **_kw: Any) -> list[list[float]]:
        return [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]

    return EmbeddingService(model=SimpleNamespace(encode=_encode))


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


@pytest.fixture()
def doc_type_env(db_migrated: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-mock")

    email = f"doctype_{uuid.uuid4().hex[:8]}@example.com"
    with SessionLocal() as db:
        with db.begin():
            org = Organization(name=f"DocType Org {uuid.uuid4()}")
            db.add(org)
            db.flush()
            user = User(
                org_id=org.id,
                email=email,
                password_hash=hash_password("SecretPass123!"),
                name="Tester",
            )
            db.add(user)
            seed_chart_of_accounts(db, org.id)
        org_id = org.id
        user_id = user.id

    yield {
        "org_id": org_id,
        "user_id": user_id,
        "email": email,
        "tmp_path": tmp_path,
    }

    with SessionLocal() as db:
        with db.begin():
            db.execute(delete(MemoryExample).where(MemoryExample.org_id == org_id))
            db.execute(delete(Transaction).where(Transaction.org_id == org_id))
            db.execute(delete(Document).where(Document.org_id == org_id))
            db.execute(delete(Account).where(Account.org_id == org_id))
            db.execute(delete(User).where(User.org_id == org_id))
            db.execute(delete(Organization).where(Organization.id == org_id))


def _create_image_doc(org_id: uuid.UUID, tmp_path: Path, label: str) -> uuid.UUID:
    raw = _make_png_bytes(label)
    sha = hashlib.sha256(raw).hexdigest()
    path = tmp_path / f"{label}.png"
    path.write_bytes(raw)
    with SessionLocal() as db:
        with db.begin():
            doc = Document(
                org_id=org_id,
                file_path=str(path),
                original_filename=f"{label}.png",
                mime_type="image/png",
                sha256=sha,
                page_count=1,
                doc_type=DocType.UNKNOWN,
                status=DocStatus.UPLOADED,
            )
            db.add(doc)
            db.flush()
            return doc.id


# ---------------------------------------------------------------------------
# Cheque tests
# ---------------------------------------------------------------------------


def test_cheque_words_figures_mismatch_forces_review(doc_type_env: dict[str, Any]) -> None:
    org_id: uuid.UUID = doc_type_env["org_id"]
    tmp_path: Path = doc_type_env["tmp_path"]
    doc_id = _create_image_doc(org_id, tmp_path, "cheque-mismatch")

    llm = GroqLLMService(
        client=_MockGroq(
            [
                {"doc_type": "cheque", "confidence": 0.99, "reason": "Cheque leaf"},
                {
                    "payee_name": "PaperMart India",
                    "amount_in_figures": "25450.00",
                    "amount_in_words": "Twenty Five Thousand only",
                    "cheque_date": "2026-12-01",
                    "bank_name": "HDFC Bank",
                    "ifsc": "HDFC0000123",
                    "cheque_number": "445566",
                    "account_last4": "4321",
                    "is_crossed": True,
                    "signature_present": True,
                    "uncertain_fields": [],
                },
                {
                    "direction": "sent",
                    "category": "Office Supplies",
                    "primary_account_code": "5500",
                    "payment_account_code": "1010",
                    "reason": "Cheque issued to stationery supplier",
                },
            ]
        ),
        cache=LLMCache(),
    )
    ocr = _MockOCR(["PaperMart India", "25450.00", "2026-12-01", "445566"])

    state = run_pipeline(
        doc_id,
        config=PipelineConfig(cheque_direction=TxnDirection.SENT),
        llm=llm,
        ocr_provider=ocr,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )

    assert state["decision"] == "needs_review"
    amt_chk = next(c for c in state["validation"] if c["check"] == "cheque_amount_match")
    assert amt_chk["passed"] is False

    with SessionLocal() as db:
        doc = db.get(Document, doc_id)
        assert doc is not None
        assert doc.status == DocStatus.NEEDS_REVIEW
        txn = db.scalar(select(Transaction).where(Transaction.document_id == doc_id))
        assert txn is not None
        assert txn.status == TxnStatus.DRAFT


def test_cheque_uncertain_payee_and_missing_direction_force_review(
    doc_type_env: dict[str, Any],
) -> None:
    org_id: uuid.UUID = doc_type_env["org_id"]
    tmp_path: Path = doc_type_env["tmp_path"]

    # Case 1: Uncertain payee even when direction provided & words match figures
    doc1_id = _create_image_doc(org_id, tmp_path, "cheque-uncertain")
    llm1 = GroqLLMService(
        client=_MockGroq(
            [
                {"doc_type": "cheque", "confidence": 0.99, "reason": "Cheque leaf"},
                {
                    "payee_name": "PaperMart India",
                    "amount_in_figures": "10000.00",
                    "amount_in_words": "Ten Thousand only",
                    "cheque_date": "2026-12-01",
                    "bank_name": "SBI",
                    "ifsc": "SBIN0000123",
                    "cheque_number": "112233",
                    "account_last4": "9876",
                    "is_crossed": True,
                    "signature_present": True,
                    "uncertain_fields": ["payee_name"],
                },
                {
                    "direction": "sent",
                    "category": "Office Supplies",
                    "primary_account_code": "5500",
                    "payment_account_code": "1010",
                    "reason": "Cheque expense",
                },
            ]
        ),
        cache=LLMCache(),
    )
    ocr1 = _MockOCR(["10000.00", "2026-12-01", "112233"])
    state1 = run_pipeline(
        doc1_id,
        config=PipelineConfig(cheque_direction=TxnDirection.SENT),
        llm=llm1,
        ocr_provider=ocr1,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )
    assert state1["decision"] == "needs_review"

    # Case 2: Clear cheque without cheque_direction specified -> asks user via review
    doc2_id = _create_image_doc(org_id, tmp_path, "cheque-nodir")
    llm2 = GroqLLMService(
        client=_MockGroq(
            [
                {"doc_type": "cheque", "confidence": 0.99, "reason": "Cheque leaf"},
                {
                    "payee_name": "Acme Traders",
                    "amount_in_figures": "10000.00",
                    "amount_in_words": "Ten Thousand only",
                    "cheque_date": "2026-12-05",
                    "bank_name": "SBI",
                    "ifsc": "SBIN0000123",
                    "cheque_number": "223344",
                    "account_last4": "9876",
                    "is_crossed": True,
                    "signature_present": True,
                    "uncertain_fields": [],
                },
                {
                    "direction": "sent",
                    "category": "Rent",
                    "primary_account_code": "5100",
                    "payment_account_code": "1010",
                    "reason": "Rent cheque",
                },
            ]
        ),
        cache=LLMCache(),
    )
    ocr2 = _MockOCR(["10000.00", "2026-12-05", "223344"])
    state2 = run_pipeline(
        doc2_id,
        config=PipelineConfig(),  # cheque_direction is None
        llm=llm2,
        ocr_provider=ocr2,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )
    assert state2["decision"] == "needs_review"


@pytest.mark.asyncio
async def test_cheque_deposited_with_upload_direction_auto_posts(
    doc_type_env: dict[str, Any],
) -> None:
    email = doc_type_env["email"]
    org_id: uuid.UUID = doc_type_env["org_id"]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        login_res = await client.post(
            "/auth/login",
            json={"email": email, "password": "SecretPass123!"},
        )
        assert login_res.status_code == 200
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

        up_res = await client.post(
            "/documents",
            headers=headers,
            files={"file": ("deposit_cheque.png", _make_png_bytes("dep-cheque"), "image/png")},
            data={"cheque_direction": "received"},
        )
        assert up_res.status_code == 201
        doc_id = uuid.UUID(up_res.json()["id"])

    llm = GroqLLMService(
        client=_MockGroq(
            [
                {"doc_type": "cheque", "confidence": 0.99, "reason": "Customer cheque"},
                {
                    "payee_name": "Our Demo Business",
                    "amount_in_figures": "25450.00",
                    "amount_in_words": "Twenty Five Thousand Four Hundred and Fifty only",
                    "cheque_date": "2026-12-05",
                    "bank_name": "ICICI Bank",
                    "ifsc": "ICIC0000100",
                    "cheque_number": "998877",
                    "account_last4": "1122",
                    "is_crossed": True,
                    "signature_present": True,
                    "uncertain_fields": [],
                },
                {
                    "direction": "sent",  # Should be overridden by cheque_direction=received
                    "category": "Sales Revenue",
                    "primary_account_code": "4000",
                    "payment_account_code": "1010",
                    "reason": "Deposited cheque",
                },
            ]
        ),
        cache=LLMCache(),
    )
    ocr = _MockOCR(["25450.00", "2026-12-05", "998877"])

    state = run_pipeline(
        doc_id,
        llm=llm,
        ocr_provider=ocr,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )

    assert state["decision"] == "auto_post"
    with SessionLocal() as db:
        doc = db.get(Document, doc_id)
        assert doc is not None
        assert doc.status == DocStatus.APPROVED
        txn = db.scalar(
            select(Transaction).where(
                Transaction.org_id == org_id,
                Transaction.document_id == doc_id,
            )
        )
        assert txn is not None
        assert txn.status == TxnStatus.POSTED
        assert txn.direction == TxnDirection.RECEIVED


# ---------------------------------------------------------------------------
# Bank Statement & Expense List tests (image + API per-row review)
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
async def test_bank_statement_rows_validation_duplicates_and_per_row_approve(
    doc_type_env: dict[str, Any],
) -> None:
    org_id: uuid.UUID = doc_type_env["org_id"]
    email = doc_type_env["email"]
    tmp_path: Path = doc_type_env["tmp_path"]

    # Seed one already-posted transaction matching Row 1 to test duplicate detection
    with SessionLocal() as db:
        with db.begin():
            lines = default_entry(
                direction=TxnDirection.SENT,
                category="Bank Charges",
                amount=Decimal("500.00"),
            )
            post_transaction(
                org_id,
                txn_data={
                    "txn_date": date(2026, 12, 2),
                    "description": "NEFT Vendor Settlement",
                    "counterparty": "NEFT Vendor Settlement",
                    "direction": TxnDirection.SENT,
                    "amount": Decimal("500.00"),
                    "category": "Bank Charges",
                    "status": TxnStatus.POSTED,
                    "source": "manual",
                },
                lines=lines,
                db=db,
            )

    doc_id = _create_image_doc(org_id, tmp_path, "bank-stmt")
    llm = GroqLLMService(
        client=_MockGroq(
            [
                {"doc_type": "bank_statement", "confidence": 0.96, "reason": "Statement table"},
                {
                    "account_holder": "Demo Org Pvt Ltd",
                    "period_start": "2026-12-01",
                    "period_end": "2026-12-05",
                    "rows": [
                        {
                            "date": "2026-12-01",
                            "description": "Opening Receipt from Client",
                            "debit": None,
                            "credit": "10000.00",
                            "balance": "10000.00",
                        },
                        {
                            "date": "2026-12-02",
                            "description": "NEFT Vendor Settlement",
                            "debit": "500.00",
                            "credit": None,
                            "balance": "9500.00",
                        },
                        {
                            "date": "2026-12-03",
                            "description": "Office Tea & Snacks",
                            "debit": "250.00",
                            "credit": None,
                            "balance": "9000.00",  # Deliberately inconsistent (should be 9250.00)
                        },
                    ],
                    "uncertain_fields": [],
                },
                # 3 row mapper calls
                {
                    "direction": "received",
                    "category": "Sales Revenue",
                    "primary_account_code": "4000",
                    "payment_account_code": "1010",
                    "reason": "Client receipt",
                },
                {
                    "direction": "sent",
                    "category": "Bank Charges",
                    "primary_account_code": "5700",
                    "payment_account_code": "1010",
                    "reason": "Vendor payment",
                },
                {
                    "direction": "sent",
                    "category": "Miscellaneous Expense",
                    "primary_account_code": "5900",
                    "payment_account_code": "1010",
                    "reason": "Snacks expense",
                },
            ]
        ),
        cache=LLMCache(),
    )
    ocr = _MockOCR(["10000.00", "500.00", "250.00"])

    state = run_pipeline(
        doc_id,
        llm=llm,
        ocr_provider=ocr,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )

    assert state["decision"] == "needs_review"
    rb_chk = next(c for c in state["validation"] if c["check"] == "running_balance")
    assert rb_chk["passed"] is False
    assert "expected 9250.00" in rb_chk["detail"].lower()

    dup_chk = next(c for c in state["validation"] if c["check"] == "duplicate")
    assert dup_chk["passed"] is False
    assert "[1]" in dup_chk["detail"]

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        login_res = await client.post(
            "/auth/login",
            json={"email": email, "password": "SecretPass123!"},
        )
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

        detail_res = await client.get(f"/documents/{doc_id}", headers=headers)
        assert detail_res.status_code == 200
        detail = detail_res.json()
        assert len(detail["rows"]) == 3
        assert detail["rows"][0]["status"] == "draft"
        assert detail["rows"][1]["is_duplicate"] is True

        # Approve row 0
        row0 = detail["rows"][0]
        app0 = await client.post(
            f"/documents/{doc_id}/rows/{row0['transaction_id']}/approve",
            headers=headers,
            json={"lines": row0["lines"], "category": row0["category"]},
        )
        assert app0.status_code == 200
        assert app0.json()["status"] == "needs_review"

        # Document stays needs_review until remaining draft rows are resolved
        mid_detail = (await client.get(f"/documents/{doc_id}", headers=headers)).json()
        assert mid_detail["status"] == "needs_review"
        assert mid_detail["rows"][0]["status"] == "posted"

        # Void duplicate row 1 and approve row 2
        row1 = detail["rows"][1]
        rej1 = await client.post(
            f"/documents/{doc_id}/rows/{row1['transaction_id']}/reject",
            headers=headers,
            json={"reason": "Duplicate of already posted entry"},
        )
        assert rej1.status_code == 200

        row2 = detail["rows"][2]
        app2 = await client.post(
            f"/documents/{doc_id}/rows/{row2['transaction_id']}/approve",
            headers=headers,
            json={"lines": row2["lines"], "category": "Miscellaneous Expense"},
        )
        assert app2.status_code == 200

        final_detail = (await client.get(f"/documents/{doc_id}", headers=headers)).json()
        assert final_detail["status"] == "approved"


def test_expense_list_creates_draft_rows(doc_type_env: dict[str, Any]) -> None:
    org_id: uuid.UUID = doc_type_env["org_id"]
    tmp_path: Path = doc_type_env["tmp_path"]
    doc_id = _create_image_doc(org_id, tmp_path, "expense-list")

    llm = GroqLLMService(
        client=_MockGroq(
            [
                {"doc_type": "expense_list", "confidence": 0.94, "reason": "Cash register sheet"},
                {
                    "rows": [
                        {
                            "date": "2026-12-04",
                            "description": "Cab Fare Airport",
                            "amount": "850.00",
                            "direction": "sent",
                        },
                        {
                            "date": "2026-12-05",
                            "description": "Scrap Sale Cash",
                            "amount": "1200.00",
                            "direction": "received",
                        },
                    ],
                    "uncertain_fields": [],
                },
                {
                    "direction": "sent",
                    "category": "Travel",
                    "primary_account_code": "5300",
                    "payment_account_code": "1000",
                    "reason": "Travel expense",
                },
                {
                    "direction": "received",
                    "category": "Other Income",
                    "primary_account_code": "4100",
                    "payment_account_code": "1000",
                    "reason": "Misc cash receipt",
                },
            ]
        ),
        cache=LLMCache(),
    )
    ocr = _MockOCR(["850.00", "1200.00", "Cab Fare"])

    state = run_pipeline(
        doc_id,
        llm=llm,
        ocr_provider=ocr,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )

    assert state["decision"] == "needs_review"
    with SessionLocal() as db:
        txns = list(
            db.scalars(
                select(Transaction)
                .where(Transaction.org_id == org_id, Transaction.document_id == doc_id)
                .order_by(Transaction.txn_date.asc())
            )
        )
        assert len(txns) == 2
        assert txns[0].status == TxnStatus.DRAFT
        assert txns[0].direction == TxnDirection.SENT
        assert txns[0].amount == Decimal("850.00")
        assert txns[1].direction == TxnDirection.RECEIVED
        assert txns[1].amount == Decimal("1200.00")


# ---------------------------------------------------------------------------
# CSV & XLSX upload + column mapping + pipeline tests
# ---------------------------------------------------------------------------


@pytest.mark.asyncio
@pytest.mark.parametrize("ext", ["csv", "xlsx"])
async def test_tabular_upload_column_mapping_and_per_row_approve(
    doc_type_env: dict[str, Any], ext: str
) -> None:
    email = doc_type_env["email"]
    org_id: uuid.UUID = doc_type_env["org_id"]

    df = pd.DataFrame(
        [
            {
                "Txn Date": "2026-12-01",
                "Narration": "Client A Payment",
                "Withdrawal": "",
                "Deposit": "15000.00",
                "Closing Bal": "15000.00",
            },
            {
                "Txn Date": "2026-12-02",
                "Narration": "AWS Cloud Hosting",
                "Withdrawal": "2400.00",
                "Deposit": "",
                "Closing Bal": "12600.00",
            },
        ]
    )

    if ext == "csv":
        file_bytes = df.to_csv(index=False).encode("utf-8")
        mime = "text/csv"
    else:
        buf = io.BytesIO()
        df.to_excel(buf, index=False, engine="openpyxl")
        file_bytes = buf.getvalue()
        mime = "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        login_res = await client.post(
            "/auth/login",
            json={"email": email, "password": "SecretPass123!"},
        )
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}

        up_res = await client.post(
            "/documents",
            headers=headers,
            files={"file": (f"bank_export.{ext}", file_bytes, mime)},
        )
        assert up_res.status_code == 201
        doc_id = uuid.UUID(up_res.json()["id"])

    mock_groq = _MockGroq(
        [
            # 1) Column mapping ONLY (text model)
            {
                "doc_type": "bank_statement",
                "date_column": "Txn Date",
                "description_column": "Narration",
                "debit_column": "Withdrawal",
                "credit_column": "Deposit",
                "amount_column": None,
                "direction_column": None,
                "balance_column": "Closing Bal",
                "uncertain_fields": [],
            },
            # 2) Row 0 mapping
            {
                "direction": "received",
                "category": "Sales Revenue",
                "primary_account_code": "4000",
                "payment_account_code": "1010",
                "reason": "Client deposit",
            },
            # 3) Row 1 mapping
            {
                "direction": "sent",
                "category": "Utilities",
                "primary_account_code": "5200",
                "payment_account_code": "1010",
                "reason": "Cloud utilities",
            },
        ]
    )
    llm = GroqLLMService(client=mock_groq, cache=LLMCache())
    ocr = _MockOCR([])

    state = run_pipeline(
        doc_id,
        llm=llm,
        ocr_provider=ocr,
        embedder=_fake_embedder(),
        today=date(2026, 12, 12),
    )

    assert ocr.called == 0
    assert state["decision"] == "needs_review"
    assert state["doc_type"] == "bank_statement"
    # Verify running balance passes on exact CSV/XLSX numbers
    rb_chk = next(c for c in state["validation"] if c["check"] == "running_balance")
    assert rb_chk["passed"] is True

    # Ensure only text model was called (never vision model)
    assert all(call["model"] == "text-mock" for call in mock_groq.calls)

    with SessionLocal() as db:
        ocr_ev = db.scalar(
            select(AgentEvent).where(
                AgentEvent.document_id == doc_id,
                AgentEvent.node == "ocr_crosscheck",
            )
        )
        assert ocr_ev is not None
        assert ocr_ev.status == "skipped"

        ext_row = db.scalar(select(Extraction).where(Extraction.document_id == doc_id))
        assert ext_row is not None
        assert len(ext_row.fields["rows"]) == 2
        assert ext_row.fields["rows"][1]["debit"] == "2400.00"

    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        login_res = await client.post(
            "/auth/login",
            json={"email": email, "password": "SecretPass123!"},
        )
        headers = {"Authorization": f"Bearer {login_res.json()['access_token']}"}
        detail = (await client.get(f"/documents/{doc_id}", headers=headers)).json()
        assert len(detail["rows"]) == 2
        for row in detail["rows"]:
            app_res = await client.post(
                f"/documents/{doc_id}/rows/{row['transaction_id']}/approve",
                headers=headers,
                json={"lines": row["lines"], "category": row["category"]},
            )
            assert app_res.status_code == 200

        final_doc = (await client.get(f"/documents/{doc_id}", headers=headers)).json()
        assert final_doc["status"] == "approved"
        assert all(r["status"] == "posted" for r in final_doc["rows"])
