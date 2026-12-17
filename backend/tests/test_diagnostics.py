from __future__ import annotations

import json
import uuid
from pathlib import Path
from types import SimpleNamespace
from typing import Any

from PIL import Image, ImageDraw

from app.services.ocr import OCRLine, OCRProvider, OCRResult
from diagnostics.experiments import estimate_experiment_budget, ocr_keyword_classify
from diagnostics.llm_tracer import DiagnosticLLMRunner
from diagnostics.run import run_diagnostics
from diagnostics.taxonomy import FAILURE_TAXONOMY, classify_failure_stage


def _make_sample_image(path: Path, lines: list[str]) -> Path:
    img = Image.new("RGB", (900, 600), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 880, 580], outline=(0, 0, 0), width=2)
    y = 50
    for text in lines:
        draw.text((40, y), text, fill=(0, 0, 0))
        y += 45
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


class _FakeGroqClient:
    def __init__(self, responses: list[Any]) -> None:
        self._responses = list(responses)
        self.calls: list[dict[str, Any]] = []
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        if not self._responses:
            raise AssertionError("Unexpected extra Groq call in diagnostics test")
        item = self._responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return SimpleNamespace(
            choices=[SimpleNamespace(message=SimpleNamespace(content=json.dumps(item)))],
            usage=SimpleNamespace(prompt_tokens=150, completion_tokens=50),
        )


class _FakeOCR(OCRProvider):
    def __init__(self, by_name: dict[str, list[str]]) -> None:
        self.by_name = by_name

    def extract_text(self, image_path: Path) -> OCRResult:
        lines = []
        for k, vals in self.by_name.items():
            if k in str(image_path):
                lines = vals
                break
        return OCRResult(
            lines=[
                OCRLine(text=line, bbox=[[0, 0], [10, 0], [10, 10], [0, 10]], confidence=0.95)
                for line in lines
            ]
        )


def test_taxonomy_stage_k_infra_error_is_separate() -> None:
    res = classify_failure_stage(
        expected_doc_type="cheque",
        predicted_doc_type="unknown",
        errors=["classify API error: Error code: 404 - model_not_found"],
        schema_errors=[],
        ocr_text="",
        field_comparisons=[],
        validation_results=[],
    )
    assert res is not None
    assert res.code == "K"
    assert res.name == FAILURE_TAXONOMY["K"]
    assert res.is_infra is True


def test_diagnostics_harness_end_to_end_and_scrubbing(tmp_path: Path) -> None:
    samples_dir = tmp_path / "samples"
    out_dir = tmp_path / "out"
    report_path = tmp_path / "DIAGNOSIS.md"

    # 1. Working invoice control
    inv_img = _make_sample_image(
        samples_dir / "invoice" / "inv_01.png",
        ["TAX INVOICE", "PaperMart India", "INV-101", "Total 1180.00"],
    )
    inv_img.with_suffix(".json").write_text(
        json.dumps(
            {
                "doc_type": "invoice",
                "reference_date": "2026-12-17",
                "fields": {
                    "vendor_name": "PaperMart India",
                    "vendor_gstin": "27AAPFU0939F1ZV",
                    "invoice_number": "INV-101",
                    "invoice_date": "2026-12-01",
                    "subtotal": "1000.00",
                    "total_tax": "180.00",
                    "total_amount": "1180.00",
                    "line_items": [{"description": "Supplies", "amount": "1000.00"}],
                    "payment_status": "paid",
                },
            }
        ),
        encoding="utf-8",
    )

    # 2. Failed cheque sample containing sensitive PAN & >=9 digit account number
    chq_img = _make_sample_image(
        samples_dir / "cheque" / "chq_01.png",
        ["HDFC Bank", "Pay Acme Corp", "Rupees Twenty Five Thousand Only", "25000.00"],
    )
    chq_img.with_suffix(".json").write_text(
        json.dumps(
            {
                "doc_type": "cheque",
                "fields": {
                    "payee_name": "Acme Corp",
                    "amount_in_figures": "25000.00",
                    "amount_in_words": "Twenty Five Thousand Only",
                    "cheque_date": "2026-12-02",
                    "bank_name": "HDFC Bank",
                    "ifsc": "HDFC0000123",
                    "cheque_number": "445566",
                },
            }
        ),
        encoding="utf-8",
    )

    # 3. Infra-error sample (Groq 404 -> Stage K)
    rcp_img = _make_sample_image(samples_dir / "receipt" / "rcp_01.png", ["Receipt #9", "Total 250.00"])
    rcp_img.with_suffix(".json").write_text(
        json.dumps({"doc_type": "receipt", "fields": {"vendor_name": "Cafe Demo", "total_amount": "250.00"}}),
        encoding="utf-8",
    )

    fake_client = _FakeGroqClient(
        [
            # chq_01 classify + extract (samples scanned alphabetically: cheque -> invoice -> receipt)
            {"doc_type": "cheque", "confidence": 0.91, "reason": "Cheque leaf"},
            {
                "payee_name": "Wrong Hallucinated Co PAN ABCDE1234F Ac 123456789012",
                "amount_in_figures": "25000.00",
                "amount_in_words": "Twenty Five Thousand Only",
                "cheque_date": "2026-12-02",
                "bank_name": "HDFC Bank",
                "ifsc": "HDFC0000123",
                "cheque_number": "445566",
                "account_last4": "9012",
                "is_crossed": True,
                "signature_present": True,
                "uncertain_fields": [],
            },
            # inv_01 classify + extract
            {"doc_type": "invoice", "confidence": 0.98, "reason": "Tax Invoice"},
            {
                "vendor_name": "PaperMart India",
                "vendor_gstin": "27AAPFU0939F1ZV",
                "invoice_number": "INV-101",
                "invoice_date": "2026-12-01",
                "subtotal": "1000.00",
                "total_tax": "180.00",
                "total_amount": "1180.00",
                "line_items": [{"description": "Supplies", "amount": "1000.00"}],
                "uncertain_fields": [],
            },
            # rcp_01 classify hits 404 infra error
            RuntimeError("Error code: 404 - {'error': {'code': 'model_not_found'}}"),
        ]
    )

    fake_ocr = _FakeOCR(
        {
            "cheque__chq_01": [
                "HDFC Bank",
                "Pay Acme Corp",
                "25000.00",
                "Account 123456789012 PAN ABCDE1234F MICR: 400002019 123456",
            ],
            "invoice__inv_01": ["PaperMart India", "INV-101", "2026-12-01", "1180.00"],
            "receipt__rcp_01": ["Cafe Demo", "250.00"],
        }
    )

    runner = DiagnosticLLMRunner(cache_dir=out_dir / ".cache", client=fake_client, temperature=0.0)
    res = run_diagnostics(
        samples_dir=samples_dir,
        out_dir=out_dir,
        experiments=[],
        vision_model="qwen/qwen3.8-27b",
        text_model="openai/gpt-oss-120b",
        diagnosis_md_path=report_path,
        runner=runner,
        ocr_provider=fake_ocr,
    )

    assert res["samples"] == 3
    inv_comp = json.loads((out_dir / "samples" / "invoice__inv_01" / "comparison.json").read_text(encoding="utf-8"))
    assert inv_comp["primary_failure"] is None
    assert (out_dir / "summary.csv").exists()
    assert (out_dir / "experiments.csv").exists()
    assert report_path.exists()
    assert res["worst_failure_panels"] == 2  # chq_01 + rcp_01

    # Verify per-sample artifact files + strict scrubbing across ALL files written to disk
    for file_written in out_dir.rglob("*"):
        if file_written.is_file() and file_written.suffix in (".json", ".csv", ".md"):
            content = file_written.read_text(encoding="utf-8")
            assert "123456789012" not in content
            assert "ABCDE1234F" not in content
            assert "400002019" not in content

    report_text = report_path.read_text(encoding="utf-8")
    assert "123456789012" not in report_text
    assert "## 1. Setup Summary" in report_text
    assert "## 10. Appendix: Per-Sample Summary Table" in report_text
    assert "K (INFRA/CONFIG)" in report_text
    assert "payment_status" in report_text


def test_ocr_keyword_classifier_and_budget(tmp_path: Path) -> None:
    dt_chq, conf_chq, _ = ocr_keyword_classify("HDFC BANK Pay Acme Or Bearer IFSC HDFC0000123")
    assert dt_chq.value == "cheque"
    assert conf_chq >= 0.8

    dt_stmt, _, _ = ocr_keyword_classify("STATEMENT OF ACCOUNT Opening Balance Closing Balance Debit Credit")
    assert dt_stmt.value == "bank_statement"

    samples = []
    budget = estimate_experiment_budget(samples, ["E1", "E2", "E4", "E5"])
    assert budget["calls_by_stage"]["E1"] == 0
    assert budget["TOTAL_ESTIMATED_CALLS"] == 0
    assert budget["ESTIMATED_TOTAL_TOKENS"] == 0


def test_finish_reason_length_flags_stage_h_and_templates_validator(tmp_path: Path) -> None:
    from diagnostics.templates import generate_blank_templates, validate_sample_templates

    trunc = classify_failure_stage(
        expected_doc_type="invoice",
        predicted_doc_type="invoice",
        errors=[],
        schema_errors=["JSON decode failed"],
        ocr_text="Invoice 100",
        field_comparisons=[],
        validation_results=[],
        finish_reasons=["length"],
    )
    assert trunc is not None
    assert trunc.code == "H"

    sdir = tmp_path / "gt_samples"
    _make_sample_image(sdir / "cheque" / "c1.png", ["Pay Demo"])
    _make_sample_image(sdir / "invoice" / "i1.png", ["Invoice Demo"])
    created = generate_blank_templates(sdir, reference_date="2026-12-17")
    assert len(created) == 2

    val_before = validate_sample_templates(sdir)
    assert val_before["total_images"] == 2
    assert val_before["ready_count"] == 0
    assert val_before["incomplete_count"] == 2

    # Fill i1 completely and revalidate
    (sdir / "invoice" / "i1.json").write_text(
        json.dumps(
            {
                "doc_type": "invoice",
                "fields": {
                    "vendor_name": "Demo",
                    "invoice_number": "INV-1",
                    "invoice_date": "2026-12-01",
                    "subtotal": "100.00",
                    "total_tax": "18.00",
                    "total_amount": "118.00",
                    "payment_status": "paid",
                },
            }
        ),
        encoding="utf-8",
    )
    val_after = validate_sample_templates(sdir)
    assert val_after["ready_count"] == 1
    assert val_after["incomplete_count"] == 1
