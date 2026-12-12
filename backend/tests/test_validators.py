from __future__ import annotations

import json
import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from alembic import command
from alembic.config import Config
from PIL import Image, ImageDraw
from sqlalchemy import delete

from app.agents.extractor import extract_document
from app.core.config import settings
from app.db.seed import seed_chart_of_accounts
from app.db.session import SessionLocal
from app.models.entities import (
    Account,
    AgentEvent,
    Document,
    Extraction,
    Organization,
    Transaction,
)
from app.models.enums import DocStatus, DocType, TxnDirection, TxnStatus
from app.schemas.extraction import InvoiceOrReceipt
from app.services.confidence import (
    ConfidenceWeights,
    compute_overall_confidence,
    should_auto_post,
)
from app.services.ledger import default_entry, post_transaction
from app.services.llm import GroqLLMService, LLMCache
from app.services.ocr import OCRLine, OCRResult, RapidOCRProvider
from app.validators import (
    compute_gstin_check_digit,
    evaluate_ocr_agreement,
    indian_words_to_decimal,
    validate_and_score_extraction,
    validate_cheque_amount_match,
    validate_cheque_validity,
    validate_date_valid,
    validate_duplicate,
    validate_gstin,
    validate_ocr_agreement,
    validate_tax_split,
    validate_totals,
)


def _make_text_image(path: Path, lines: list[str]) -> Path:
    img = Image.new("RGB", (900, 350), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    y = 40
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0))
        y += 50
    img.save(path, format="PNG")
    return path


def test_rapidocr_provider_mock_and_real(tmp_path: Path) -> None:
    img_path = _make_text_image(
        tmp_path / "ocr_sample.png",
        ["SYNTHETIC INVOICE", "INV-2026-009", "12/12/2026", "TOTAL 1180.00"],
    )

    fake_engine = lambda _p: (  # noqa: E731
        [
            [[[10, 10], [200, 10], [200, 40], [10, 40]], "INV-2026-009", 0.98],
            [[[10, 50], [200, 50], [200, 80], [10, 80]], "TOTAL 1180.00", 0.95],
        ],
        [0.01, 0.01, 0.01],
    )
    provider = RapidOCRProvider(engine=fake_engine)
    res = provider.extract_pages([img_path])
    assert len(res.lines) == 2
    assert res.lines[0].text == "INV-2026-009"
    assert res.lines[0].confidence == pytest.approx(0.98)
    assert len(res.lines[0].bbox) == 4
    assert "TOTAL 1180.00" in res.full_text
    assert res.to_json()[0]["text"] == "INV-2026-009"

    # Real CPU RapidOCR initialization and execution on synthetic image
    real_provider = RapidOCRProvider()
    real_res = real_provider.extract_text(img_path)
    assert isinstance(real_res, OCRResult)
    assert all(isinstance(line, OCRLine) and len(line.bbox) == 4 for line in real_res.lines)


def test_totals_and_tax_split_validators() -> None:
    valid_inv = InvoiceOrReceipt(
        line_items=[
            {"description": "Paper", "amount": Decimal("600.00")},
            {"description": "Toner", "amount": Decimal("400.00")},
        ],
        subtotal=Decimal("1000.00"),
        cgst=Decimal("90.00"),
        sgst=Decimal("90.00"),
        igst=Decimal("0.00"),
        total_tax=Decimal("180.00"),
        total_amount=Decimal("1180.00"),
    )
    assert validate_totals(valid_inv)["passed"] is True
    assert validate_tax_split(valid_inv)["passed"] is True

    # 0.01 rounding tolerance allowed; 0.02 rejected
    within_tol = valid_inv.model_copy(update={"total_amount": Decimal("1180.01")})
    assert validate_totals(within_tol)["passed"] is True

    outside_tol = valid_inv.model_copy(update={"total_amount": Decimal("1180.02")})
    res_bad_total = validate_totals(outside_tol)
    assert res_bad_total["passed"] is False
    assert "total_amount" in res_bad_total["detail"]

    bad_lines = valid_inv.model_copy(update={"subtotal": Decimal("990.00")})
    res_bad_lines = validate_totals(bad_lines)
    assert res_bad_lines["passed"] is False
    assert "line_items" in res_bad_lines["detail"]

    bad_tax = valid_inv.model_copy(update={"cgst": Decimal("100.00")})
    res_bad_tax = validate_tax_split(bad_tax)
    assert res_bad_tax["passed"] is False
    assert "total_tax" in res_bad_tax["detail"]


def test_date_valid_validator() -> None:
    ref = date(2026, 12, 12)
    assert validate_date_valid("2026-12-12", today=ref)["passed"] is True
    assert validate_date_valid("12/12/2026", today=ref)["passed"] is True
    assert validate_date_valid("2021-12-12", max_age_years=5, today=ref)["passed"] is True

    assert validate_date_valid("2026-12-13", today=ref)["passed"] is False
    assert validate_date_valid("2021-12-11", max_age_years=5, today=ref)["passed"] is False
    assert validate_date_valid("not-a-date", today=ref)["passed"] is False
    assert validate_date_valid(None, today=ref)["passed"] is False

    # Leap-day safe 5-year check
    assert validate_date_valid("2024-02-29", max_age_years=5, today=date(2024, 2, 29))["passed"] is True


@pytest.mark.parametrize(
    ("gstin", "expected_pass"),
    [
        ("27AAPFU0939F1ZV", True),
        ("29ABCDE1234F1Z" + compute_gstin_check_digit("29ABCDE1234F1Z"), True),
        ("38AAACR5055K1Z" + compute_gstin_check_digit("38AAACR5055K1Z"), True),
        ("27AAPFU0939F1ZA", False),  # wrong check digit
        ("00AAPFU0939F1ZV", False),  # invalid state code 00
        ("39AAPFU0939F1Z" + compute_gstin_check_digit("39AAPFU0939F1Z"), False),  # invalid state 39
        ("27AAPFU0939F1AV", False),  # 14th char must be Z
        ("27AAPFU0939F1Z", False),   # too short (14 chars)
        ("27123456789F1ZV", False),  # invalid PAN structure
    ],
)
def test_gstin_validator(gstin: str, expected_pass: bool) -> None:
    res = validate_gstin(gstin)
    assert res["check"] == "gstin"
    assert res["passed"] is expected_pass


@pytest.mark.parametrize(
    ("words", "expected"),
    [
        ("Twenty Five Thousand Four Hundred and Fifty only", Decimal("25450.00")),
        ("One Lakh Two Thousand", Decimal("102000.00")),
        (
            "Rupees Two Crore Five Lakh Three Thousand Seventy Five and Fifty Paise Only",
            Decimal("20503075.50"),
        ),
        ("Five Hundred Rupees and Five Paise Only", Decimal("500.05")),
        ("Nineteen Lacs Ninety-Nine Thousand Nine Hundred Ninety Nine", Decimal("1999999.00")),
        ("Fifty Paise Only", Decimal("0.50")),
        ("INR Ten Thousand", Decimal("10000.00")),
    ],
)
def test_indian_number_words_conversion(words: str, expected: Decimal) -> None:
    assert indian_words_to_decimal(words) == expected


def test_cheque_validators() -> None:
    ok = validate_cheque_amount_match(
        "Twenty Five Thousand Four Hundred and Fifty only", Decimal("25450.00")
    )
    assert ok["passed"] is True

    mismatch = validate_cheque_amount_match(
        "One Lakh Two Thousand", Decimal("102500.00")
    )
    assert mismatch["passed"] is False
    assert "Mismatch" in mismatch["detail"]

    ref = date(2026, 12, 12)
    assert validate_cheque_validity("2026-10-01", today=ref)["passed"] is True
    assert validate_cheque_validity("2026-09-12", today=ref)["passed"] is True
    assert validate_cheque_validity("2026-09-11", today=ref)["passed"] is False  # > 3 months
    assert validate_cheque_validity("2026-12-15", today=ref)["passed"] is False  # post-dated
    assert (
        validate_cheque_validity("2026-12-15", max_post_dated_days=7, today=ref)["passed"]
        is True
    )


def test_ocr_agreement_validator() -> None:
    fields = {
        "invoice_number": "INV-2026-001",
        "invoice_date": "2026-12-12",
        "total_amount": "1180.00",
    }
    indian_ocr = "TAX INVOICE\nInv No: INV-2026-001\nDate: 12/12/2026\nGrand Total: Rs. 1,180.00"
    res, score = evaluate_ocr_agreement(fields, indian_ocr)
    assert res["passed"] is True
    assert score == 1.0

    bad_ocr = "TAX INVOICE\nInv No: INV-2026-999\nDate: 12/12/2026\nGrand Total: Rs. 2,500.00"
    res_bad = validate_ocr_agreement(fields, bad_ocr)
    assert res_bad["passed"] is False
    disagreed_part = res_bad["detail"].split(" (checked:")[0]
    assert "total_amount" in disagreed_part
    assert "invoice_number" in disagreed_part
    assert "invoice_date" not in disagreed_part


def test_confidence_scoring_is_deterministic_dominant() -> None:
    # Even if classifier says 0.99, failed validators + OCR disagreement + uncertain fields prevent auto-post
    low_validations = [
        {"check": "totals", "passed": False, "detail": "mismatch"},
        {"check": "tax_split", "passed": True, "detail": "ok"},
        {"check": "date_valid", "passed": True, "detail": "ok"},
        {"check": "ocr_agreement", "passed": False, "detail": "amount differs"},
    ]
    low_score = compute_overall_confidence(
        classifier_confidence=0.99,
        validation_results=low_validations,
        ocr_agreement_score=0.33,
        uncertain_fields=["vendor_gstin", "invoice_number"],
    )
    assert low_score < Decimal("0.850")
    assert should_auto_post(low_score, low_validations) is False

    # All validators passing + OCR agreement + 0 uncertain fields -> eligible for auto-post
    good_validations = [
        {"check": "totals", "passed": True, "detail": "ok"},
        {"check": "tax_split", "passed": True, "detail": "ok"},
        {"check": "date_valid", "passed": True, "detail": "ok"},
        {"check": "ocr_agreement", "passed": True, "detail": "ok"},
    ]
    high_score = compute_overall_confidence(
        classifier_confidence=0.80,
        validation_results=good_validations,
        ocr_agreement_score=1.0,
        uncertain_fields=[],
    )
    assert high_score >= Decimal("0.850")
    assert should_auto_post(high_score, good_validations) is True

    # Configurable weights work
    custom = ConfidenceWeights(classifier=0.0, validators=0.5, ocr_agreement=0.5, certainty=0.0)
    custom_score = compute_overall_confidence(
        classifier_confidence=0.10,
        validation_results=good_validations,
        ocr_agreement_score=1.0,
        uncertain_fields=["ignored"],
        weights=custom,
    )
    assert custom_score == Decimal("1.000")


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


def test_duplicate_validator_and_extractor_pipeline_against_postgres(
    db_migrated: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-test-model")
    img_path = _make_text_image(tmp_path / "bill.png", ["Acme", "INV-777", "1180.00"])

    with SessionLocal() as db:
        with db.begin():
            org_a = Organization(name=f"Val Org A {uuid.uuid4()}")
            org_b = Organization(name=f"Val Org B {uuid.uuid4()}")
            db.add_all([org_a, org_b])
            db.flush()
            accounts_a = seed_chart_of_accounts(db, org_a.id)
            org_a_id = org_a.id
            org_b_id = org_b.id
            accounts_a_ids = {name: acc.id for name, acc in accounts_a.items()}

    try:
        # 1. Create an existing posted transaction with an extracted invoice_number in Org A
        with SessionLocal() as db:
            with db.begin():
                doc1 = Document(
                    org_id=org_a_id,
                    file_path=str(img_path),
                    sha256="a" * 64,
                    doc_type=DocType.INVOICE,
                    doc_type_confidence=Decimal("0.920"),
                    status=DocStatus.APPROVED,
                )
                db.add(doc1)
                db.flush()

                ext1 = Extraction(
                    document_id=doc1.id,
                    version=1,
                    fields={"invoice_number": "INV-777", "total_amount": "1180.00"},
                )
                db.add(ext1)
                db.flush()
                doc1_id = doc1.id
                ext1_id = ext1.id

        post_transaction(
            org_a_id,
            {
                "document_id": doc1_id,
                "extraction_id": ext1_id,
                "txn_date": date(2026, 12, 10),
                "counterparty": "Acme Supplies Pvt Ltd",
                "direction": TxnDirection.SENT,
                "amount": Decimal("1180.00"),
                "category": "Office Supplies",
                "status": TxnStatus.POSTED,
                "source": "auto",
            },
            default_entry(
                "sent",
                "Office Supplies",
                Decimal("1180.00"),
                Decimal("180.00"),
                accounts_by_name=accounts_a_ids,
            ),
        )

        # 2. Verify duplicate checks
        with SessionLocal() as db:
            dup_cp = validate_duplicate(
                db,
                org_a_id,
                counterparty="acme supplies pvt ltd",
                amount=Decimal("1180.00"),
                txn_date="2026-12-10",
            )
            assert dup_cp["passed"] is False

            dup_inv = validate_duplicate(
                db,
                org_a_id,
                counterparty="Different Name",
                amount=Decimal("999.00"),
                txn_date="2026-12-11",
                invoice_number="inv-777",
            )
            assert dup_inv["passed"] is False

            # Org B must not see Org A's transaction as duplicate
            other_org_ok = validate_duplicate(
                db,
                org_b_id,
                counterparty="Acme Supplies Pvt Ltd",
                amount=Decimal("1180.00"),
                txn_date="2026-12-10",
                invoice_number="INV-777",
            )
            assert other_org_ok["passed"] is True

        # 3. Run extractor output (mocked Groq) directly through validator + confidence runner
        ext_payload = {
            "vendor_name": "Fresh Vendor Ltd",
            "vendor_gstin": "27AAPFU0939F1ZV",
            "invoice_number": "INV-888",
            "invoice_date": "2026-12-11",
            "line_items": [{"description": "Cloud Hosting", "amount": 1000.00}],
            "subtotal": 1000.00,
            "cgst": 90.00,
            "sgst": 90.00,
            "total_tax": 180.00,
            "total_amount": 1180.00,
            "currency": "INR",
            "uncertain_fields": [],
        }
        mock_client = SimpleNamespace(
            chat=SimpleNamespace(
                completions=SimpleNamespace(
                    create=lambda **_kw: SimpleNamespace(
                        choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(ext_payload)))],
                        usage=SimpleNamespace(prompt_tokens=100, completion_tokens=50),
                    )
                )
            )
        )
        llm = GroqLLMService(client=mock_client, cache=LLMCache(cache_dir=tmp_path / "cache"))
        ocr_res = OCRResult(
            lines=[
                OCRLine("Fresh Vendor Ltd", [[0, 0], [10, 0], [10, 10], [0, 10]], 0.99),
                OCRLine("INV-888", [[0, 12], [10, 12], [10, 22], [0, 22]], 0.98),
                OCRLine("11/12/2026", [[0, 24], [10, 24], [10, 34], [0, 34]], 0.97),
                OCRLine("Total 1,180.00", [[0, 36], [10, 36], [10, 46], [0, 46]], 0.99),
            ]
        )

        with SessionLocal() as db:
            with db.begin():
                doc2 = Document(
                    org_id=org_a_id,
                    file_path=str(img_path),
                    sha256="b" * 64,
                    doc_type=DocType.INVOICE,
                    doc_type_confidence=Decimal("0.910"),
                    status=DocStatus.PROCESSING,
                )
                db.add(doc2)
                db.flush()

                ext2 = extract_document(db, doc2, [img_path], llm=llm)
                results, overall = validate_and_score_extraction(
                    doc2,
                    ext2,
                    db=db,
                    ocr_result=ocr_res,
                    today=date(2026, 12, 12),
                )
                assert all(r["passed"] for r in results), results
                assert overall >= Decimal("0.850")
                assert ext2.validation_results == results
                assert ext2.overall_confidence == overall
                assert "INV-888" in (ext2.ocr_text or "")
    finally:
        with SessionLocal() as db:
            with db.begin():
                db.execute(delete(Transaction).where(Transaction.org_id.in_([org_a_id, org_b_id])))
                db.execute(delete(Document).where(Document.org_id.in_([org_a_id, org_b_id])))
                db.execute(delete(Account).where(Account.org_id.in_([org_a_id, org_b_id])))
                db.execute(delete(Organization).where(Organization.id.in_([org_a_id, org_b_id])))
