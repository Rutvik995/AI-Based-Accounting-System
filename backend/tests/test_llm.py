from __future__ import annotations

import json
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import httpx
import pytest
from groq import RateLimitError
from PIL import Image, ImageDraw

from app.agents import classify_and_extract, classify_document, extract_document
from app.core.config import settings
from app.models.entities import AgentEvent, Document, Extraction
from app.models.enums import DocStatus, DocType, TxnDirection
from app.prompts import PROMPTS_DIR, load_prompt
from app.schemas.extraction import (
    BankStatement,
    Cheque,
    Classification,
    ExpenseList,
    InvoiceOrReceipt,
)
from app.services.llm import (
    GroqLLMService,
    LLMCache,
    LLMConfigurationError,
    LLMValidationError,
)


def _make_sample_invoice_image(path: Path) -> Path:
    img = Image.new("RGB", (800, 500), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 780, 480], outline=(0, 0, 0), width=2)
    draw.text((40, 50), "TAX INVOICE", fill=(0, 0, 0))
    draw.text((40, 100), "Vendor: Acme Supplies Pvt Ltd", fill=(0, 0, 0))
    draw.text((40, 140), "Invoice No: INV-2026-001", fill=(0, 0, 0))
    draw.text((40, 180), "Date: 12/12/2026", fill=(0, 0, 0))
    draw.text((40, 220), "Item: Office Paper  Qty: 2  Amount: 1000.00", fill=(0, 0, 0))
    draw.text((40, 260), "CGST 9%: 90.00  SGST 9%: 90.00", fill=(0, 0, 0))
    draw.text((40, 300), "Total: 1180.00 INR", fill=(0, 0, 0))
    img.save(path, format="JPEG", quality=85)
    return path


def _make_completion(content: str, prompt_tokens: int = 120, completion_tokens: int = 45) -> Any:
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
        next_item = self._outcomes.pop(0)
        if isinstance(next_item, Exception):
            raise next_item
        return next_item


def test_prompts_contain_mandatory_rules() -> None:
    prompt_files = sorted(PROMPTS_DIR.glob("*.txt"))
    assert len(prompt_files) >= 5
    for path in prompt_files:
        text, version = load_prompt(path.stem)
        assert version == path.stem
        lower = text.lower()
        assert "only json" in lower
        assert "null" in lower
        assert "never guess digits" in lower
        assert "uncertain_fields" in text
        assert "YYYY-MM-DD" in text
        assert "DD/MM/YYYY" in text
        assert "without currency symbols" in lower


def test_extraction_schemas_validation() -> None:
    cls = Classification(doc_type=DocType.INVOICE, confidence=0.95, reason="Has GSTIN and totals")
    assert cls.doc_type == DocType.INVOICE

    cheque = Cheque(
        payee_name="ABC Traders",
        amount_in_figures="25000.50",
        cheque_date="2026-12-12",
        account_last4="123456789012",
        is_crossed=True,
        signature_present=True,
    )
    assert cheque.amount_in_figures == Decimal("25000.50")
    assert cheque.account_last4 == "9012"

    stmt = BankStatement(
        account_holder="Demo India Pvt Ltd",
        period_start="2026-11-01",
        period_end="2026-11-30",
        rows=[{"date": "2026-11-05", "description": "NEFT", "debit": "500.00", "balance": "9500.00"}],
    )
    assert len(stmt.rows) == 1
    assert stmt.rows[0].debit == Decimal("500.00")

    exp = ExpenseList(
        rows=[{"date": "2026-12-01", "description": "Tea", "amount": "120.00", "direction": "sent"}]
    )
    assert exp.rows[0].direction == TxnDirection.SENT


def test_llm_vision_call_base64_and_model_from_config(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-test-model")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-test-model")

    img_path = _make_sample_invoice_image(tmp_path / "inv.jpg")
    invoice_payload = {
        "vendor_name": "Acme Supplies Pvt Ltd",
        "invoice_number": "INV-2026-001",
        "invoice_date": "2026-12-12",
        "line_items": [
            {"description": "Office Paper", "quantity": 2, "unit_price": 500.0, "amount": 1000.0}
        ],
        "subtotal": 1000.0,
        "cgst": 90.0,
        "sgst": 90.0,
        "total_tax": 180.0,
        "total_amount": 1180.0,
        "currency": "INR",
        "uncertain_fields": [],
    }
    mock_client = MockGroqClient([_make_completion(json.dumps(invoice_payload), 210, 88)])
    service = GroqLLMService(client=mock_client, cache=LLMCache(cache_dir=tmp_path / "cache"))

    prompt_text, prompt_version = load_prompt("extract_invoice_v1")
    result = service.call_json(
        prompt=prompt_text,
        prompt_version=prompt_version,
        schema=InvoiceOrReceipt,
        file_sha256="a" * 64,
        image_paths=[img_path],
    )

    assert isinstance(result.parsed, InvoiceOrReceipt)
    assert result.parsed.vendor_name == "Acme Supplies Pvt Ltd"
    assert result.parsed.invoice_date == date(2026, 12, 12)
    assert result.parsed.total_amount == Decimal("1180.0")
    assert result.model_name == "vision-test-model"
    assert result.tokens_in == 210
    assert result.tokens_out == 88
    assert result.latency_ms >= 0
    assert result.cache_hit is False

    # Verify base64 image payload sent to Groq
    sent_call = mock_client.calls[0]
    assert sent_call["model"] == "vision-test-model"
    user_content = sent_call["messages"][0]["content"]
    assert user_content[0]["type"] == "text"
    assert user_content[1]["type"] == "image_url"
    assert user_content[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")

    # Missing model config raises clear error
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "")
    with pytest.raises(LLMConfigurationError, match="GROQ_VISION_MODEL"):
        service.call_json(
            prompt=prompt_text,
            prompt_version=prompt_version,
            schema=InvoiceOrReceipt,
            file_sha256="b" * 64,
            image_paths=[img_path],
        )


def test_llm_json_retries_up_to_two_times(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-test-model")
    img_path = _make_sample_invoice_image(tmp_path / "inv.jpg")

    # Fails twice (bad JSON, then schema error), succeeds on 3rd attempt (retry #2)
    valid_cls = json.dumps({"doc_type": "invoice", "confidence": 0.92, "reason": "GST invoice"})
    client_recover = MockGroqClient(
        [
            _make_completion("not json at all", 50, 10),
            _make_completion(json.dumps({"doc_type": "invoice", "confidence": 2.5}), 60, 15),
            _make_completion(f"```json\n{valid_cls}\n```", 70, 20),
        ]
    )
    service = GroqLLMService(client=client_recover, cache=LLMCache(cache_dir=tmp_path / "c1"))
    res = service.call_json(
        prompt="classify",
        prompt_version="classify_v1",
        schema=Classification,
        file_sha256="c" * 64,
        image_paths=[img_path],
    )
    assert res.parsed.doc_type == DocType.INVOICE
    assert res.retries == 2
    assert res.tokens_in == 180
    assert res.tokens_out == 45
    assert len(client_recover.calls) == 3

    # Fails all 3 attempts -> raises LLMValidationError
    client_fail = MockGroqClient(
        [
            _make_completion("{bad1", 10, 5),
            _make_completion("{bad2", 10, 5),
            _make_completion("{bad3", 10, 5),
        ]
    )
    service_fail = GroqLLMService(client=client_fail, cache=LLMCache(cache_dir=tmp_path / "c2"))
    with pytest.raises(LLMValidationError) as exc_info:
        service_fail.call_json(
            prompt="classify",
            prompt_version="classify_v1",
            schema=Classification,
            file_sha256="d" * 64,
            image_paths=[img_path],
        )
    assert exc_info.value.retries == 2
    assert len(exc_info.value.raw_outputs) == 3


def test_llm_rate_limit_exponential_backoff(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-test-model")
    delays: list[float] = []

    req = httpx.Request("POST", "https://api.groq.com/openai/v1/chat/completions")
    resp_429 = httpx.Response(429, request=req)
    rate_err = RateLimitError("Rate limit exceeded", response=resp_429, body=None)

    client = MockGroqClient(
        [
            rate_err,
            rate_err,
            _make_completion(json.dumps({"doc_type": "receipt", "confidence": 0.88, "reason": "ok"})),
        ]
    )
    service = GroqLLMService(
        client=client,
        cache=LLMCache(cache_dir=tmp_path / "c3"),
        base_backoff_seconds=1.0,
        sleep_fn=delays.append,
    )
    res = service.call_json(
        prompt="classify",
        prompt_version="classify_v1",
        schema=Classification,
        file_sha256="e" * 64,
    )
    assert res.parsed.doc_type == DocType.RECEIPT
    assert delays == [1.0, 2.0]


def test_llm_cache_keyed_by_sha256_prompt_version_model(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-model-a")
    img_path = _make_sample_invoice_image(tmp_path / "inv.jpg")
    cache_dir = tmp_path / "llm_cache"

    payload = json.dumps({"doc_type": "invoice", "confidence": 0.9, "reason": "Invoice"})
    client1 = MockGroqClient([_make_completion(payload, 100, 25)])
    svc1 = GroqLLMService(client=client1, cache=LLMCache(cache_dir=cache_dir))

    r1 = svc1.call_json(
        prompt="p",
        prompt_version="classify_v1",
        schema=Classification,
        file_sha256="f" * 64,
        image_paths=[img_path],
    )
    assert r1.cache_hit is False
    assert len(client1.calls) == 1

    # New service instance sharing disk cache hits cache without API call
    client2 = MockGroqClient([])
    svc2 = GroqLLMService(client=client2, cache=LLMCache(cache_dir=cache_dir))
    r2 = svc2.call_json(
        prompt="p",
        prompt_version="classify_v1",
        schema=Classification,
        file_sha256="f" * 64,
        image_paths=[img_path],
    )
    assert r2.cache_hit is True
    assert r2.parsed.doc_type == DocType.INVOICE
    assert len(client2.calls) == 0

    # Changing prompt_version or model misses cache
    client3 = MockGroqClient(
        [_make_completion(payload), _make_completion(payload)]
    )
    svc3 = GroqLLMService(client=client3, cache=LLMCache(cache_dir=cache_dir))
    r3 = svc3.call_json(
        prompt="p",
        prompt_version="classify_v2",
        schema=Classification,
        file_sha256="f" * 64,
        image_paths=[img_path],
    )
    assert r3.cache_hit is False

    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-model-b")
    r4 = svc3.call_json(
        prompt="p",
        prompt_version="classify_v1",
        schema=Classification,
        file_sha256="f" * 64,
        image_paths=[img_path],
    )
    assert r4.cache_hit is False
    assert len(client3.calls) == 2


def test_classifier_and_extractor_agents_with_mocked_groq(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-test-model")
    img_path = _make_sample_invoice_image(tmp_path / "inv.jpg")

    class FakeSession:
        def __init__(self) -> None:
            self.added: list[Any] = []

        def scalar(self, stmt: Any) -> Any:
            return 0  # max extraction version = 0 -> next version = 1

        def add(self, obj: Any) -> None:
            if getattr(obj, "id", None) is None and hasattr(obj, "version"):
                obj.id = uuid.uuid4()
            self.added.append(obj)

        def flush(self) -> None:
            pass

    doc = Document(
        id=uuid.uuid4(),
        org_id=uuid.uuid4(),
        file_path=str(img_path),
        sha256="1" * 64,
        page_count=1,
        doc_type=DocType.UNKNOWN,
        status=DocStatus.UPLOADED,
    )

    cls_json = json.dumps({"doc_type": "invoice", "confidence": 0.94, "reason": "Tax invoice"})
    ext_json = json.dumps(
        {
            "vendor_name": "Acme Supplies Pvt Ltd",
            "invoice_number": "INV-2026-001",
            "invoice_date": "2026-12-12",
            "line_items": [
                {"description": "Office Paper", "quantity": 2, "unit_price": 500, "amount": 1000}
            ],
            "subtotal": 1000.00,
            "cgst": 90.00,
            "sgst": 90.00,
            "total_tax": 180.00,
            "total_amount": 1180.00,
            "currency": "INR",
            "uncertain_fields": [],
        }
    )

    client = MockGroqClient([_make_completion(cls_json, 80, 20), _make_completion(ext_json, 150, 95)])
    llm = GroqLLMService(client=client, cache=LLMCache(cache_dir=tmp_path / "agent_cache"))
    db = FakeSession()

    cls_outcome, extraction = classify_and_extract(db, doc, [img_path], llm=llm)  # type: ignore[arg-type]

    assert cls_outcome.classification is not None
    assert cls_outcome.classification.doc_type == DocType.INVOICE
    assert doc.doc_type == DocType.INVOICE
    assert doc.doc_type_confidence == Decimal("0.94")
    assert isinstance(extraction, Extraction)
    assert extraction.version == 1
    assert extraction.fields["vendor_name"] == "Acme Supplies Pvt Ltd"
    assert extraction.fields["total_amount"] == "1180.0"
    assert extraction.tokens_in == 150
    assert extraction.tokens_out == 95

    events = [item for item in db.added if isinstance(item, AgentEvent)]
    assert [e.node for e in events] == ["classify", "extract"]
    assert all(e.status == "ok" for e in events)

    # Multi-page (>3 pages) bank statement processes page by page and merges rows
    stmt_pages = [_make_sample_invoice_image(tmp_path / f"p{i}.jpg") for i in range(1, 5)]
    stmt_doc = Document(
        id=uuid.uuid4(),
        org_id=uuid.uuid4(),
        file_path=str(stmt_pages[0]),
        sha256="2" * 64,
        page_count=4,
        doc_type=DocType.BANK_STATEMENT,
        doc_type_confidence=Decimal("0.910"),
        status=DocStatus.UPLOADED,
    )
    page_outputs = [
        _make_completion(
            json.dumps(
                {
                    "account_holder": "Demo India Pvt Ltd",
                    "period_start": "2026-11-01",
                    "period_end": "2026-11-30",
                    "rows": [{"date": f"2026-11-0{i}", "description": f"Txn {i}", "debit": 100 * i}],
                    "uncertain_fields": [],
                }
            ),
            40,
            20,
        )
        for i in range(1, 5)
    ]
    stmt_client = MockGroqClient(page_outputs)
    stmt_llm = GroqLLMService(client=stmt_client, cache=LLMCache(cache_dir=tmp_path / "stmt_cache"))
    stmt_db = FakeSession()
    stmt_ext = extract_document(stmt_db, stmt_doc, stmt_pages, llm=stmt_llm)  # type: ignore[arg-type]
    assert len(stmt_client.calls) == 4
    assert len(stmt_ext.fields["rows"]) == 4
    assert stmt_ext.tokens_in == 160


@pytest.mark.skipif(
    not settings.GROQ_API_KEY
    or settings.GROQ_API_KEY == "your_groq_api_key_here"
    or not settings.GROQ_VISION_MODEL,
    reason="GROQ_API_KEY and GROQ_VISION_MODEL must be set for live Groq integration test",
)
def test_live_groq_invoice_extraction(tmp_path: Path) -> None:
    img_path = _make_sample_invoice_image(tmp_path / "live_invoice.jpg")
    prompt_text, prompt_version = load_prompt("extract_invoice_v1")
    service = GroqLLMService(cache=LLMCache(cache_dir=tmp_path / "live_cache"))
    result = service.call_json(
        prompt=prompt_text,
        prompt_version=prompt_version,
        schema=InvoiceOrReceipt,
        file_sha256="live-" + uuid.uuid4().hex,
        image_paths=[img_path],
    )
    assert isinstance(result.parsed, InvoiceOrReceipt)
    assert result.tokens_in > 0
    assert result.latency_ms > 0
