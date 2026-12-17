from __future__ import annotations

import io
import json
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from alembic import command
from alembic.config import Config
from PIL import Image, ImageDraw
from sqlalchemy import delete, select

from app.agents.graph import run_pipeline as real_run_pipeline
from app.core.config import settings
from app.core.security import hash_password
from app.db.seed import seed_chart_of_accounts
from app.db.session import SessionLocal
from app.main import app
from app.models.entities import (
    Account,
    Correction,
    Document,
    MemoryExample,
    Organization,
    Transaction,
    User,
)
from app.models.enums import AccountType, DocStatus, TxnDirection, TxnStatus
from app.services.embeddings import EMBEDDING_DIM, EmbeddingService
from app.services.ledger import default_entry, post_transaction
from app.services.llm import GroqLLMService, LLMCache
from app.services.ocr import OCRLine, OCRProvider, OCRResult


def _make_png_bytes(label: str) -> bytes:
    img = Image.new("RGB", (700, 400), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 680, 380], outline=(0, 0, 0), width=2)
    draw.text((40, 60), f"SYNTHETIC INVOICE {label}", fill=(0, 0, 0))
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return buf.getvalue()


def _make_completion(content: str) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=80, completion_tokens=30),
    )


class _MockGroq:
    def __init__(self, payloads: list[dict[str, Any]]) -> None:
        self._payloads = list(payloads)
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **_kw: Any) -> Any:
        return _make_completion(json.dumps(self._payloads.pop(0)))


class _MockOCR(OCRProvider):
    def __init__(self, lines: list[str]) -> None:
        self._lines = lines

    def extract_text(self, image_path: Path) -> OCRResult:
        return OCRResult(
            lines=[
                OCRLine(text=line, bbox=[[0, 0], [10, 0], [10, 10], [0, 10]], confidence=0.97)
                for line in self._lines
            ]
        )


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


@pytest.fixture()
def api_orgs(db_migrated: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    monkeypatch.setattr(settings, "STORAGE_DIR", tmp_path / "storage")
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-mock")

    email_a = f"alice_{uuid.uuid4().hex[:8]}@example.com"
    email_b = f"bob_{uuid.uuid4().hex[:8]}@example.com"

    with SessionLocal() as db:
        with db.begin():
            org_a = Organization(name=f"API Org A {uuid.uuid4()}")
            org_b = Organization(name=f"API Org B {uuid.uuid4()}")
            db.add_all([org_a, org_b])
            db.flush()

            acc_a = seed_chart_of_accounts(db, org_a.id)
            acc_b = seed_chart_of_accounts(db, org_b.id)

            user_a = User(
                org_id=org_a.id,
                email=email_a,
                password_hash=hash_password("secret-a"),
                name="Alice",
            )
            user_b = User(
                org_id=org_b.id,
                email=email_b,
                password_hash=hash_password("secret-b"),
                name="Bob",
            )
            db.add_all([user_a, user_b])
            db.flush()

            info = {
                "org_a_id": org_a.id,
                "org_b_id": org_b.id,
                "email_a": email_a,
                "email_b": email_b,
                "acc_a": {k: v.id for k, v in acc_a.items()},
                "acc_b": {k: v.id for k, v in acc_b.items()},
            }

    try:
        yield info
    finally:
        with SessionLocal() as db:
            with db.begin():
                org_ids = [info["org_a_id"], info["org_b_id"]]
                db.execute(delete(MemoryExample).where(MemoryExample.org_id.in_(org_ids)))
                db.execute(delete(Correction).where(Correction.org_id.in_(org_ids)))
                db.execute(delete(Transaction).where(Transaction.org_id.in_(org_ids)))
                db.execute(delete(Document).where(Document.org_id.in_(org_ids)))
                db.execute(delete(Account).where(Account.org_id.in_(org_ids)))
                db.execute(delete(User).where(User.org_id.in_(org_ids)))
                db.execute(delete(Organization).where(Organization.id.in_(org_ids)))


@pytest.mark.asyncio
async def test_auth_login_and_org_isolation(api_orgs: dict[str, Any]) -> None:
    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        # Unauthenticated requests fail clearly with 401
        r_unauth = await client.get("/documents")
        assert r_unauth.status_code == 401

        # Bad password fails with 401
        r_bad = await client.post(
            "/auth/login",
            json={"email": api_orgs["email_a"], "password": "wrong"},
        )
        assert r_bad.status_code == 401
        assert "Invalid email or password" in r_bad.json()["detail"]

        # Valid login succeeds
        r_ok = await client.post(
            "/auth/login",
            json={"email": api_orgs["email_a"], "password": "secret-a"},
        )
        assert r_ok.status_code == 200
        tok_a = r_ok.json()["access_token"]
        assert r_ok.json()["org_id"] == str(api_orgs["org_a_id"])

        r_bob = await client.post(
            "/auth/login",
            json={"email": api_orgs["email_b"], "password": "secret-b"},
        )
        tok_b = r_bob.json()["access_token"]

        # Bob cannot upload pretending to be Org A (403)
        r_cross = await client.post(
            "/documents",
            headers={"Authorization": f"Bearer {tok_b}"},
            data={"org_id": str(api_orgs["org_a_id"])},
            files={"file": ("bill.png", _make_png_bytes("CROSS"), "image/png")},
        )
        assert r_cross.status_code == 403

        # Alice uploads a document; Bob cannot list or view it
        r_up = await client.post(
            "/documents",
            headers={"Authorization": f"Bearer {tok_a}"},
            files={"file": ("alice.png", _make_png_bytes("ALICE-1"), "image/png")},
        )
        assert r_up.status_code == 201
        doc_id = r_up.json()["id"]

        r_bob_detail = await client.get(
            f"/documents/{doc_id}",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        assert r_bob_detail.status_code == 404

        r_bob_list = await client.get(
            "/documents",
            headers={"Authorization": f"Bearer {tok_b}"},
        )
        assert r_bob_list.status_code == 200
        assert r_bob_list.json() == []


@pytest.mark.asyncio
async def test_auto_login_dev_only_localhost_and_404_when_disabled(
    db_migrated: None, monkeypatch: pytest.MonkeyPatch
) -> None:
    from app.core.config import settings

    # Default (False) -> 404 Not Found
    monkeypatch.setattr(settings, "ALLOW_AUTO_LOGIN", False)
    local_transport = httpx.ASGITransport(app=app, client=("127.0.0.1", 50000))
    async with httpx.AsyncClient(transport=local_transport, base_url="http://test") as client:
        r_disabled = await client.post("/auth/auto")
        assert r_disabled.status_code == 404

    # Enabled for non-localhost IP -> rejected
    monkeypatch.setattr(settings, "ALLOW_AUTO_LOGIN", True)
    remote_transport = httpx.ASGITransport(app=app, client=("203.0.113.10", 50000))
    async with httpx.AsyncClient(transport=remote_transport, base_url="http://test") as client:
        r_remote = await client.post("/auth/auto")
        assert r_remote.status_code == 403

    # Enabled from localhost -> 200 + scoped token
    async with httpx.AsyncClient(transport=local_transport, base_url="http://test") as client:
        r_auto = await client.post("/auth/auto")
        assert r_auto.status_code == 200
        data = r_auto.json()
        assert data["access_token"]
        assert data["email"] == "demo@accounting.local"

        r_docs = await client.get(
            "/documents",
            headers={"Authorization": f"Bearer {data['access_token']}"},
        )
        assert r_docs.status_code == 200


@pytest.mark.asyncio
async def test_document_process_approve_corrections_and_reject_flow(
    api_orgs: dict[str, Any], tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    fake_embedder = EmbeddingService(
        model=SimpleNamespace(
            encode=lambda texts, **_kw: [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]
        )
    )
    monkeypatch.setattr("app.services.embeddings.get_embedding_service", lambda: fake_embedder)
    monkeypatch.setattr("app.services.memory.get_embedding_service", lambda: fake_embedder)

    def _mocked_run_pipeline(doc_id: uuid.UUID, cfg: dict[str, Any] | None = None):
        llm = GroqLLMService(
            client=_MockGroq(
                [
                    {"doc_type": "invoice", "confidence": 0.90, "reason": "Invoice"},
                    {
                        "vendor_name": "Wrong Vendor Name",
                        "invoice_number": "INV-EDIT-1",
                        "invoice_date": "2026-12-10",
                        "line_items": [{"description": "Supplies", "amount": 1000.0}],
                        "subtotal": 1000.0,
                        "total_tax": 100.0,
                        "total_amount": 1180.0,  # mismatch -> needs_review + draft txn
                        "currency": "INR",
                        "uncertain_fields": [],
                    },
                    {
                        "direction": "sent",
                        "category": "Office Supplies",
                        "primary_account_code": "5500",
                        "payment_account_code": "1010",
                        "tax_account_code": "1200",
                        "reason": "Office supplies purchase",
                    },
                ]
            ),
            cache=LLMCache(cache_dir=tmp_path / f"cache_{uuid.uuid4().hex}"),
        )
        ocr = _MockOCR(["INV-EDIT-1", "10/12/2026", "1180.00"])
        return real_run_pipeline(doc_id, cfg, llm=llm, ocr_provider=ocr, embedder=fake_embedder)

    monkeypatch.setattr("app.api.documents.run_pipeline", _mocked_run_pipeline)

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        login = await client.post(
            "/auth/login",
            json={"email": api_orgs["email_a"], "password": "secret-a"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # 1. Upload & trigger background processing
        up1 = await client.post(
            "/documents",
            headers=headers,
            files={"file": ("needs_review.png", _make_png_bytes("EDIT-1"), "image/png")},
        )
        assert up1.status_code == 201
        doc_id = up1.json()["id"]

        proc = await client.post(f"/documents/{doc_id}/process", headers=headers, json={})
        assert proc.status_code == 202
        assert proc.json()["status"] == "processing"

        # 2. List by status & inspect detail
        lst = await client.get("/documents?status=needs_review", headers=headers)
        assert lst.status_code == 200
        assert any(d["id"] == doc_id for d in lst.json())

        detail = await client.get(f"/documents/{doc_id}", headers=headers)
        assert detail.status_code == 200
        body = detail.json()
        assert body["status"] == "needs_review"

        img_resp = await client.get(f"/documents/{doc_id}/image?page=1", headers=headers)
        assert img_resp.status_code == 200
        assert img_resp.headers["content-type"].startswith("image/")
        assert body["extraction"]["fields"]["vendor_name"] == "Wrong Vendor Name"
        assert len(body["validation_results"]) >= 1
        assert body["mapping"]["transaction_status"] == "draft"
        assert len(body["trace_events"]) >= 6

        # 3. Unbalanced edited lines rejected clearly with 400
        bad_approve = await client.post(
            f"/documents/{doc_id}/approve",
            headers=headers,
            json={
                "lines": [
                    {"account_id": str(api_orgs["acc_a"]["Office Supplies"]), "debit": "1000.00", "credit": "0.00"},
                    {"account_id": str(api_orgs["acc_a"]["Bank"]), "debit": "0.00", "credit": "900.00"},
                ]
            },
        )
        assert bad_approve.status_code == 400
        assert "Unbalanced" in bad_approve.json()["detail"]

        # 4. Approve with edited fields + balanced edited journal lines
        approve = await client.post(
            f"/documents/{doc_id}/approve",
            headers=headers,
            json={
                "edited_fields": {
                    "vendor_name": "PaperMart India",
                    "total_tax": "180.00",
                },
                "lines": [
                    {"account_id": str(api_orgs["acc_a"]["Office Supplies"]), "debit": "1000.00", "credit": "0.00"},
                    {"account_id": str(api_orgs["acc_a"]["GST Input"]), "debit": "180.00", "credit": "0.00"},
                    {"account_id": str(api_orgs["acc_a"]["Bank"]), "debit": "0.00", "credit": "1180.00"},
                ],
                "category": "Office Supplies",
            },
        )
        assert approve.status_code == 200
        app_body = approve.json()
        assert app_body["status"] == "approved"
        assert app_body["corrections_saved"] == 2

        with SessionLocal() as db:
            corrs = db.scalars(
                select(Correction).where(Correction.org_id == api_orgs["org_a_id"])
            ).all()
            assert {c.field_path for c in corrs} == {"vendor_name", "total_tax"}

            mem = db.scalars(
                select(MemoryExample).where(MemoryExample.org_id == api_orgs["org_a_id"])
            ).all()
            assert len(mem) == 1
            assert mem[0].counterparty == "PaperMart India"

            posted_txn = db.scalar(
                select(Transaction).where(Transaction.id == uuid.UUID(app_body["transaction_id"]))
            )
            assert posted_txn is not None
            assert posted_txn.source == "reviewed"
            assert posted_txn.status == TxnStatus.POSTED

        # Approved doc cannot be rejected (409)
        rej_approved = await client.post(
            f"/documents/{doc_id}/reject",
            headers=headers,
            json={"reason": "Too late"},
        )
        assert rej_approved.status_code == 409

        # 5. Upload and reject a second document
        up2 = await client.post(
            "/documents",
            headers=headers,
            files={"file": ("reject_me.png", _make_png_bytes("REJECT-2"), "image/png")},
        )
        doc2_id = up2.json()["id"]
        rej = await client.post(
            f"/documents/{doc2_id}/reject",
            headers=headers,
            json={"reason": "Unreadable scan"},
        )
        assert rej.status_code == 200
        assert rej.json()["status"] == "rejected"
        assert rej.json()["reason"] == "Unreadable scan"


@pytest.mark.asyncio
async def test_accounts_transactions_ledger_and_reports(api_orgs: dict[str, Any]) -> None:
    org_a_id = api_orgs["org_a_id"]
    acc_a = api_orgs["acc_a"]

    # Seed two posted transactions across two months + categories
    post_transaction(
        org_a_id,
        {
            "txn_date": date(2026, 11, 15),
            "direction": TxnDirection.RECEIVED,
            "amount": Decimal("5900.00"),
            "counterparty": "Client Alpha",
            "description": "Consulting invoice",
            "category": "Sales",
            "status": TxnStatus.POSTED,
            "source": "manual",
        },
        default_entry("received", "Sales", Decimal("5900.00"), Decimal("900.00"), accounts_by_name=acc_a),
    )
    post_transaction(
        org_a_id,
        {
            "txn_date": date(2026, 12, 5),
            "direction": TxnDirection.SENT,
            "amount": Decimal("1180.00"),
            "counterparty": "PaperMart",
            "description": "Paper",
            "category": "Office Supplies",
            "status": TxnStatus.POSTED,
            "source": "auto",
        },
        default_entry("sent", "Office Supplies", Decimal("1180.00"), Decimal("180.00"), accounts_by_name=acc_a),
    )

    transport = httpx.ASGITransport(app=app)
    async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
        login = await client.post(
            "/auth/login",
            json={"email": api_orgs["email_a"], "password": "secret-a"},
        )
        headers = {"Authorization": f"Bearer {login.json()['access_token']}"}

        # Accounts GET + POST + duplicate code 409
        r_accts = await client.get("/accounts", headers=headers)
        assert r_accts.status_code == 200
        assert len(r_accts.json()) == 18

        r_new_acc = await client.post(
            "/accounts",
            headers=headers,
            json={"code": "5800", "name": "Software Subscriptions", "type": AccountType.EXPENSE.value},
        )
        assert r_new_acc.status_code == 201
        assert r_new_acc.json()["code"] == "5800"

        r_dup_acc = await client.post(
            "/accounts",
            headers=headers,
            json={"code": "5800", "name": "Duplicate", "type": AccountType.EXPENSE.value},
        )
        assert r_dup_acc.status_code == 409

        # Transactions filters
        r_txns_dec = await client.get(
            "/transactions?start_date=2026-12-01&direction=sent&category=Office%20Supplies",
            headers=headers,
        )
        assert r_txns_dec.status_code == 200
        assert len(r_txns_dec.json()) == 1
        assert r_txns_dec.json()[0]["counterparty"] == "PaperMart"

        # Ledger grouped by account
        r_ledger = await client.get("/ledger", headers=headers)
        assert r_ledger.status_code == 200
        bank_group = next(g for g in r_ledger.json()["accounts"] if g["code"] == "1010")
        assert Decimal(bank_group["total_debit"]) == Decimal("5900.00")
        assert Decimal(bank_group["total_credit"]) == Decimal("1180.00")
        assert Decimal(bank_group["net_balance"]) == Decimal("4720.00")

        # Reports summary (monthly, category, balanced trial balance)
        r_rep = await client.get("/reports/summary", headers=headers)
        assert r_rep.status_code == 200
        rep = r_rep.json()
        assert len(rep["by_month"]) == 2
        nov = next(m for m in rep["by_month"] if m["month"] == "2026-11")
        dec = next(m for m in rep["by_month"] if m["month"] == "2026-12")
        assert Decimal(nov["income"]) == Decimal("5900.00")
        assert Decimal(dec["expense"]) == Decimal("1180.00")
        assert Decimal(rep["grand_total_debit"]) == Decimal(rep["grand_total_credit"])
        assert Decimal(rep["grand_total_debit"]) == Decimal("7080.00")
