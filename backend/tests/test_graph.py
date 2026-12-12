from __future__ import annotations

import hashlib
import json
import uuid
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from PIL import Image, ImageDraw
from sqlalchemy import delete, select

from app.agents.graph import run_pipeline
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
from app.models.enums import DocStatus, DocType, TxnStatus
from app.services.embeddings import EMBEDDING_DIM, EmbeddingService
from app.services.llm import GroqLLMService, LLMCache
from app.services.ocr import OCRLine, OCRProvider, OCRResult


def _make_sample_invoice(path: Path, label: str = "INV-2026-501") -> tuple[Path, str]:
    img = Image.new("RGB", (800, 500), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 780, 480], outline=(0, 0, 0), width=2)
    draw.text((40, 50), "SYNTHETIC TAX INVOICE", fill=(0, 0, 0))
    draw.text((40, 100), f"PaperMart India | {label} | 12/12/2026", fill=(0, 0, 0))
    draw.text((40, 150), "Total: 1180.00 INR", fill=(0, 0, 0))
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    return path, sha


def _make_completion(content: str, prompt_tokens: int = 100, completion_tokens: int = 40) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=prompt_tokens, completion_tokens=completion_tokens),
    )


class MockGroqClient:
    def __init__(self, outcomes: list[Any]) -> None:
        self._outcomes = list(outcomes)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._outcomes:
            raise AssertionError("Unexpected extra Groq API call")
        item = self._outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


class MockOCRProvider(OCRProvider):
    def __init__(self, text_lines: list[str]) -> None:
        self.text_lines = text_lines
        self.called = 0

    def extract_text(self, image_path: Path) -> OCRResult:
        self.called += 1
        return OCRResult(
            lines=[
                OCRLine(
                    text=line,
                    bbox=[[0.0, float(i * 20)], [100.0, float(i * 20)], [100.0, float(i * 20 + 15)], [0.0, float(i * 20 + 15)]],
                    confidence=0.98,
                )
                for i, line in enumerate(self.text_lines)
            ]
        )


def _make_fake_embedder() -> tuple[EmbeddingService, list[str]]:
    seen_texts: list[str] = []

    def _encode(texts: list[str], **_kw: Any) -> list[list[float]]:
        seen_texts.extend(texts)
        return [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]

    return EmbeddingService(model=SimpleNamespace(encode=_encode)), seen_texts


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


@pytest.fixture()
def graph_org(db_migrated: None):
    with SessionLocal() as db:
        with db.begin():
            org = Organization(name=f"Graph Org {uuid.uuid4()}")
            db.add(org)
            db.flush()
            seed_chart_of_accounts(db, org.id)
            org_id = org.id

    try:
        yield org_id
    finally:
        with SessionLocal() as db:
            with db.begin():
                db.execute(delete(MemoryExample).where(MemoryExample.org_id == org_id))
                db.execute(delete(Transaction).where(Transaction.org_id == org_id))
                db.execute(delete(Document).where(Document.org_id == org_id))
                db.execute(delete(Account).where(Account.org_id == org_id))
                db.execute(delete(Organization).where(Organization.id == org_id))


def _insert_doc(org_id: uuid.UUID, file_path: Path, sha: str) -> uuid.UUID:
    with SessionLocal() as db:
        with db.begin():
            doc = Document(
                org_id=org_id,
                file_path=str(file_path),
                original_filename=file_path.name,
                mime_type="image/png",
                sha256=sha,
                status=DocStatus.UPLOADED,
            )
            db.add(doc)
            db.flush()
            return doc.id


def test_graph_happy_path_auto_posts(
    graph_org: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-mock")
    img_path, sha = _make_sample_invoice(tmp_path / "happy" / "inv.png")
    doc_id = _insert_doc(graph_org, img_path, sha)

    cls_json = json.dumps({"doc_type": "invoice", "confidence": 0.96, "reason": "GST tax invoice"})
    ext_json = json.dumps(
        {
            "vendor_name": "PaperMart India",
            "vendor_gstin": "27AAPFU0939F1ZV",
            "invoice_number": "INV-2026-501",
            "invoice_date": "2026-12-12",
            "line_items": [{"description": "A4 Paper", "amount": 1000.00}],
            "subtotal": 1000.00,
            "cgst": 90.00,
            "sgst": 90.00,
            "total_tax": 180.00,
            "total_amount": 1180.00,
            "currency": "INR",
            "uncertain_fields": [],
        }
    )
    map_json = json.dumps(
        {
            "direction": "sent",
            "category": "Office Supplies",
            "primary_account_code": "5500",
            "payment_account_code": "1010",
            "tax_account_code": "1200",
            "reason": "Office stationery purchase",
        }
    )

    llm = GroqLLMService(
        client=MockGroqClient(
            [_make_completion(cls_json), _make_completion(ext_json), _make_completion(map_json)]
        ),
        cache=LLMCache(cache_dir=tmp_path / "cache_happy"),
    )
    ocr = MockOCRProvider(["PaperMart India", "INV-2026-501", "12/12/2026", "Total 1,180.00"])
    embedder, _ = _make_fake_embedder()

    state = run_pipeline(doc_id, llm=llm, ocr_provider=ocr, embedder=embedder)

    assert state["decision"] == "auto_post"
    assert state["errors"] == []
    assert state["overall_confidence"] >= settings.AUTO_POST_THRESHOLD
    assert all(v["passed"] for v in state["validation"])

    with SessionLocal() as db:
        doc = db.scalar(select(Document).where(Document.id == doc_id))
        assert doc is not None
        assert doc.status == DocStatus.APPROVED
        assert doc.doc_type == DocType.INVOICE

        txn = db.scalar(select(Transaction).where(Transaction.document_id == doc_id))
        assert txn is not None
        assert txn.status == TxnStatus.POSTED
        assert txn.source == "auto"
        assert txn.amount == Decimal("1180.00")

        events = db.scalars(
            select(AgentEvent)
            .where(AgentEvent.document_id == doc_id)
            .order_by(AgentEvent.id.asc())
        ).all()
        assert [e.node for e in events] == [
            "intake_check",
            "classify",
            "extract",
            "ocr_crosscheck",
            "validate",
            "map",
            "confidence_gate",
            "auto_post",
        ]


def test_graph_failing_validator_routes_to_review_with_draft(
    graph_org: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-mock")
    img_path, sha = _make_sample_invoice(tmp_path / "bad_totals" / "inv.png")
    doc_id = _insert_doc(graph_org, img_path, sha)

    cls_json = json.dumps({"doc_type": "invoice", "confidence": 0.95, "reason": "Invoice"})
    # Intentionally mismatched subtotal (1000) + tax (100) != total_amount (1180)
    ext_json = json.dumps(
        {
            "vendor_name": "PaperMart India",
            "invoice_number": "INV-2026-502",
            "invoice_date": "2026-12-12",
            "line_items": [{"description": "A4 Paper", "amount": 1000.00}],
            "subtotal": 1000.00,
            "total_tax": 100.00,
            "total_amount": 1180.00,
            "currency": "INR",
            "uncertain_fields": [],
        }
    )
    map_json = json.dumps(
        {
            "direction": "sent",
            "category": "Office Supplies",
            "primary_account_code": "5500",
            "payment_account_code": "1010",
            "tax_account_code": "1200",
            "reason": "Office stationery purchase",
        }
    )

    llm = GroqLLMService(
        client=MockGroqClient(
            [_make_completion(cls_json), _make_completion(ext_json), _make_completion(map_json)]
        ),
        cache=LLMCache(cache_dir=tmp_path / "cache_bad_val"),
    )
    ocr = MockOCRProvider(["INV-2026-502", "12/12/2026", "1180.00"])
    embedder, _ = _make_fake_embedder()

    state = run_pipeline(doc_id, llm=llm, ocr_provider=ocr, embedder=embedder)

    assert state["decision"] == "needs_review"
    totals_checks = [v for v in state["validation"] if v["check"] == "totals"]
    assert len(totals_checks) == 1 and totals_checks[0]["passed"] is False

    with SessionLocal() as db:
        doc = db.scalar(select(Document).where(Document.id == doc_id))
        assert doc is not None
        assert doc.status == DocStatus.NEEDS_REVIEW

        txn = db.scalar(select(Transaction).where(Transaction.document_id == doc_id))
        assert txn is not None
        assert txn.status == TxnStatus.DRAFT


def test_graph_llm_failure_and_unknown_route_to_review_without_crash(
    graph_org: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-mock")

    # Case 1: Unknown doc_type goes straight from classify -> needs_review
    img1, sha1 = _make_sample_invoice(tmp_path / "unknown" / "doc1.png")
    doc1_id = _insert_doc(graph_org, img1, sha1)
    llm_unknown = GroqLLMService(
        client=MockGroqClient(
            [_make_completion(json.dumps({"doc_type": "unknown", "confidence": 0.40, "reason": "blurry"}))]
        ),
        cache=LLMCache(cache_dir=tmp_path / "cache_unk"),
    )
    ocr = MockOCRProvider([])
    embedder, _ = _make_fake_embedder()

    s1 = run_pipeline(doc1_id, llm=llm_unknown, ocr_provider=ocr, embedder=embedder)
    assert s1["decision"] == "needs_review"
    assert ocr.called == 0

    with SessionLocal() as db:
        doc1 = db.scalar(select(Document).where(Document.id == doc1_id))
        assert doc1 is not None and doc1.status == DocStatus.NEEDS_REVIEW
        events1 = db.scalars(
            select(AgentEvent).where(AgentEvent.document_id == doc1_id).order_by(AgentEvent.id.asc())
        ).all()
        assert [e.node for e in events1] == ["intake_check", "classify", "needs_review"]

    # Case 2: Unexpected runtime failure in extract does not crash and routes to needs_review
    img2, sha2 = _make_sample_invoice(tmp_path / "fail" / "doc2.png", label="INV-2026-FAIL")
    doc2_id = _insert_doc(graph_org, img2, sha2)
    cls_ok = _make_completion(json.dumps({"doc_type": "invoice", "confidence": 0.93, "reason": "invoice"}))
    llm_crash = GroqLLMService(
        client=MockGroqClient([cls_ok, RuntimeError("Simulated Groq API outage")]),
        cache=LLMCache(cache_dir=tmp_path / "cache_crash"),
    )

    s2 = run_pipeline(doc2_id, llm=llm_crash, ocr_provider=ocr, embedder=embedder)
    assert s2["decision"] == "needs_review"
    assert any("extract failed" in err for err in s2["errors"])

    with SessionLocal() as db:
        doc2 = db.scalar(select(Document).where(Document.id == doc2_id))
        assert doc2 is not None and doc2.status == DocStatus.NEEDS_REVIEW
        err_event = db.scalar(
            select(AgentEvent).where(
                AgentEvent.document_id == doc2_id,
                AgentEvent.node == "extract",
            )
        )
        assert err_event is not None and err_event.status == "error"


def test_graph_toggled_off_stages_are_skipped(
    graph_org: uuid.UUID, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-mock")
    img_path, sha = _make_sample_invoice(tmp_path / "ablation" / "inv.png")
    doc_id = _insert_doc(graph_org, img_path, sha)

    cls_json = json.dumps({"doc_type": "invoice", "confidence": 0.70, "reason": "Invoice"})
    ext_json = json.dumps(
        {
            "vendor_name": "PaperMart India",
            "invoice_number": "INV-2026-503",
            "invoice_date": "2026-12-12",
            "total_amount": 500.00,
            "uncertain_fields": [],
        }
    )
    map_json = json.dumps(
        {
            "direction": "sent",
            "category": "Office Supplies",
            "primary_account_code": "5500",
            "payment_account_code": "1010",
            "reason": "Ablation test",
        }
    )
    llm = GroqLLMService(
        client=MockGroqClient(
            [_make_completion(cls_json), _make_completion(ext_json), _make_completion(map_json)]
        ),
        cache=LLMCache(cache_dir=tmp_path / "cache_ablation"),
    )
    ocr = MockOCRProvider(["should not be called"])
    embedder, seen_texts = _make_fake_embedder()

    state = run_pipeline(
        doc_id,
        config={
            "use_ocr_crosscheck": False,
            "use_validators": False,
            "use_memory": False,
            "use_confidence_gate": False,
        },
        llm=llm,
        ocr_provider=ocr,
        embedder=embedder,
    )

    assert ocr.called == 0
    assert seen_texts == []  # use_memory=False skipped embedding lookup
    assert state["ocr"]["skipped"] is True
    assert state["validation"] == []
    assert state["decision"] == "auto_post"

    with SessionLocal() as db:
        events = db.scalars(
            select(AgentEvent).where(AgentEvent.document_id == doc_id).order_by(AgentEvent.id.asc())
        ).all()
        by_node = {e.node: e for e in events}
        assert by_node["ocr_crosscheck"].status == "skipped"
        assert by_node["validate"].status == "skipped"
        assert by_node["auto_post"].status == "ok"
