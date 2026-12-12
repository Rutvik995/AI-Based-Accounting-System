from __future__ import annotations

import json
import subprocess
import sys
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

from app.core.config import settings
from app.db.session import SessionLocal
from app.eval.import_samples import import_samples_from_dir
from app.eval.learning_curve import run_memory_learning_curve
from app.eval.metrics import (
    compute_variant_metrics,
    estimate_cost_usd,
    evaluate_single_sample,
)
from app.eval.report import (
    export_confusion_matrix_csv,
    export_confusion_matrix_markdown,
    export_results_csv,
    export_results_markdown,
)
from app.eval.run import VARIANT_CONFIGS, evaluate_variant
from app.models.entities import EvalResult, EvalRun, EvalSample
from app.services.embeddings import EMBEDDING_DIM, EmbeddingService
from app.services.llm import GroqLLMService, LLMCache
from app.services.ocr import OCRLine, OCRProvider, OCRResult


def _make_sample_image(path: Path, lines: list[str]) -> Path:
    img = Image.new("RGB", (800, 450), (255, 255, 255))
    draw = ImageDraw.Draw(img)
    draw.rectangle([20, 20, 780, 430], outline=(0, 0, 0), width=2)
    y = 50
    for line in lines:
        draw.text((40, y), line, fill=(0, 0, 0))
        y += 50
    path.parent.mkdir(parents=True, exist_ok=True)
    img.save(path, format="PNG")
    return path


def _make_completion(content: str, p_tok: int = 120, c_tok: int = 40) -> Any:
    return SimpleNamespace(
        choices=[SimpleNamespace(message=SimpleNamespace(content=content))],
        usage=SimpleNamespace(prompt_tokens=p_tok, completion_tokens=c_tok),
    )


class SmartMockGroqClient:
    """Mock Groq client returning deterministic responses per prompt type."""

    def __init__(self, *, wrong_auto_post_on_first: bool = False) -> None:
        self.calls: list[dict[str, Any]] = []
        self.wrong_auto_post_on_first = wrong_auto_post_on_first
        self.chat = SimpleNamespace(completions=SimpleNamespace(create=self._create))

    def _create(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        content = kwargs["messages"][0]["content"]
        prompt_text = (
            content[0]["text"] if isinstance(content, list) else str(content)
        )

        if "end-to-end Indian accounting" in prompt_text:
            payload = {
                "doc_type": "invoice",
                "confidence": 0.90,
                "fields": {
                    "vendor_name": "PaperMart India",
                    "invoice_number": "INV-2026-101",
                    "invoice_date": "2026-12-10",
                    "subtotal": 1000.0,
                    "cgst": 90.0,
                    "sgst": 90.0,
                    "total_tax": 180.0,
                    "total_amount": 1180.0,
                },
                "direction": "sent",
                "category": "Office Supplies",
                "journal_lines": [
                    {"account_code": "5500", "debit": 1000.0, "credit": 0},
                    {"account_code": "1200", "debit": 180.0, "credit": 0},
                    {"account_code": "1010", "debit": 0, "credit": 1180.0},
                ],
                "reason": "Single-shot invoice mapping",
                "uncertain_fields": [],
            }
            return _make_completion(json.dumps(payload), 200, 90)

        if "classify the document" in prompt_text.lower():
            return _make_completion(
                json.dumps({"doc_type": "invoice", "confidence": 0.95, "reason": "Tax invoice"}),
                80,
                25,
            )

        if "extract all visible fields" in prompt_text.lower():
            return _make_completion(
                json.dumps(
                    {
                        "vendor_name": "PaperMart India",
                        "vendor_gstin": "27AAPFU0939F1ZV",
                        "invoice_number": "INV-2026-101",
                        "invoice_date": "2026-12-10",
                        "line_items": [{"description": "A4 Paper", "amount": 1000.0}],
                        "subtotal": 1000.0,
                        "cgst": 90.0,
                        "sgst": 90.0,
                        "total_tax": 180.0,
                        "total_amount": 1180.0,
                        "currency": "INR",
                        "uncertain_fields": [],
                    }
                ),
                140,
                70,
            )

        # Mapper text call
        use_wrong = self.wrong_auto_post_on_first and len(self.calls) <= 3
        return _make_completion(
            json.dumps(
                {
                    "direction": "sent",
                    "category": "Travel" if use_wrong else "Office Supplies",
                    "primary_account_code": "5300" if use_wrong else "5500",
                    "payment_account_code": "1010",
                    "tax_account_code": "1200",
                    "reason": "Mapped office supplies",
                }
            ),
            100,
            35,
        )


class FakeOCRProvider(OCRProvider):
    def extract_text(self, image_path: Path) -> OCRResult:
        lines = [
            "TAX INVOICE",
            "PaperMart India",
            "GSTIN: 27AAPFU0939F1ZV",
            "Invoice No: INV-2026-101",
            "Date: 10/12/2026",
            "Subtotal: 1000.00",
            "CGST: 90.00",
            "SGST: 90.00",
            "Total Amount: Rs. 1,180.00",
        ]
        return OCRResult(
            lines=[
                OCRLine(text=t, bbox=[[0, 0], [10, 0], [10, 10], [0, 10]], confidence=0.98)
                for t in lines
            ]
        )


def test_metrics_normalization_confusion_matrix_and_reports() -> None:
    gt = {
        "doc_type": "invoice",
        "fields": {
            "vendor_name": "PaperMart India Pvt. Ltd.",
            "invoice_date": "2026-12-10",
            "total_amount": "1180.00",
        },
        "journal_lines": [
            {"account_code": "5500", "debit": "1000.00", "credit": "0.00"},
            {"account_code": "1200", "debit": "180.00", "credit": "0.00"},
            {"account_code": "1010", "debit": "0.00", "credit": "1180.00"},
        ],
    }

    # Sample 1: matches despite Indian date DD/MM/YYYY, comma amount, and punctuation differences
    o1 = evaluate_single_sample(
        sample_id="s1",
        sample_name="s1",
        ground_truth=gt,
        predicted={
            "doc_type": "invoice",
            "fields": {
                "vendor_name": "papermart india pvt ltd",
                "invoice_date": "10/12/2026",
                "total_amount": "1,180.0",
            },
            "journal_lines": [
                {"account_code": "5500", "debit": "1000.00", "credit": "0.00"},
                {"account_code": "1200", "debit": "180.00", "credit": "0.00"},
                {"account_code": "1010", "debit": "0.00", "credit": "1180.00"},
            ],
            "decision": "auto_post",
        },
        tokens_in=200,
        tokens_out=50,
        cost_usd=estimate_cost_usd("llama-3.3-70b-versatile", 200, 50),
        latency_ms=300,
    )
    assert o1.doc_type_correct is True
    assert all(o1.field_matches.values())
    assert o1.journal_correct is True
    assert o1.zero_corrections is True

    # Sample 2: auto-posted wrong journal entry -> counts toward auto_post_error_rate
    o2 = evaluate_single_sample(
        sample_id="s2",
        sample_name="s2",
        ground_truth=gt,
        predicted={
            "doc_type": "receipt",
            "fields": {
                "vendor_name": "PaperMart India Pvt. Ltd.",
                "invoice_date": "2026-12-10",
                "total_amount": "1200.00",
            },
            "journal_lines": [
                {"account_code": "5900", "debit": "1200.00", "credit": "0.00"},
                {"account_code": "1010", "debit": "0.00", "credit": "1200.00"},
            ],
            "decision": "auto_post",
        },
        tokens_in=200,
        tokens_out=50,
        cost_usd=Decimal("0.00020"),
        latency_ms=400,
    )
    assert o2.zero_corrections is False

    summary = compute_variant_metrics("full_agent", "test", [o1, o2])
    assert summary.doc_type_accuracy == pytest.approx(0.5)
    assert summary.journal_entry_accuracy == pytest.approx(0.5)
    assert summary.auto_post_rate == pytest.approx(1.0)
    assert summary.auto_post_error_rate == pytest.approx(0.5)
    assert summary.zero_correction_share == pytest.approx(0.5)
    assert summary.field_metrics["vendor_name"].f1 == pytest.approx(1.0)
    assert summary.field_metrics["total_amount"].f1 == pytest.approx(0.5)

    csv_text = export_results_csv([summary])
    md_text = export_results_markdown([summary])
    cm_csv = export_confusion_matrix_csv(summary.confusion_matrix)
    cm_md = export_confusion_matrix_markdown(summary.confusion_matrix)
    assert "full_agent" in csv_text
    assert "| full_agent |" in md_text
    assert "invoice" in cm_csv and "receipt" in cm_md


@pytest.fixture(scope="module")
def db_migrated() -> None:
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


def test_import_eval_variants_learning_curve_and_cli(
    db_migrated: None, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    monkeypatch.setattr(settings, "GROQ_VISION_MODEL", "vision-eval-mock")
    monkeypatch.setattr(settings, "GROQ_TEXT_MODEL", "text-eval-mock")

    prefix = f"ev_{uuid.uuid4().hex[:8]}"
    dev_dir = tmp_path / "dev_samples"
    test_dir = tmp_path / "test_samples"

    sample_gt = {
        "doc_type": "invoice",
        "fields": {
            "vendor_name": "PaperMart India",
            "vendor_gstin": "27AAPFU0939F1ZV",
            "invoice_number": "INV-2026-101",
            "invoice_date": "2026-12-10",
            "subtotal": "1000.00",
            "total_tax": "180.00",
            "total_amount": "1180.00",
        },
        "journal_lines": [
            {"account_code": "5500", "debit": "1000.00", "credit": "0.00"},
            {"account_code": "1200", "debit": "180.00", "credit": "0.00"},
            {"account_code": "1010", "debit": "0.00", "credit": "1180.00"},
        ],
    }

    for split_dir, split_name, count in ((dev_dir, "dev", 2), (test_dir, "test", 2)):
        for i in range(1, count + 1):
            stem = f"{prefix}_{split_name}_{i}"
            img_p = _make_sample_image(
                split_dir / f"{stem}.png",
                [
                    "TAX INVOICE",
                    "PaperMart India",
                    f"{split_name.upper()} INV-2026-10{i}",
                    "Total 1180.00",
                ],
            )
            (split_dir / f"{stem}.json").write_text(
                json.dumps({**sample_gt, "name": stem, "split": split_name}),
                encoding="utf-8",
            )
            assert img_p.exists()

    created_sample_names = [f"{prefix}_dev_1", f"{prefix}_dev_2", f"{prefix}_test_1", f"{prefix}_test_2"]
    created_run_ids: list[uuid.UUID] = []

    fake_embedder = EmbeddingService(
        model=SimpleNamespace(
            encode=lambda texts, **_kw: [[1.0] + [0.0] * (EMBEDDING_DIM - 1) for _ in texts]
        )
    )
    mock_client = SmartMockGroqClient()
    llm = GroqLLMService(client=mock_client, cache=LLMCache(cache_dir=tmp_path / "llm_cache"))
    ocr = FakeOCRProvider()

    try:
        with SessionLocal() as db:
            with db.begin():
                imp_dev = import_samples_from_dir(db, dev_dir, default_split="dev")
                imp_test = import_samples_from_dir(db, test_dir, default_split="test")
                assert len(imp_dev) == 2
                assert len(imp_test) == 2

                # Split leakage guard: cannot re-import dev sample into test
                leak_dir = tmp_path / "leak"
                _make_sample_image(leak_dir / f"{prefix}_dev_1.png", ["LEAK"])
                (leak_dir / f"{prefix}_dev_1.json").write_text(
                    json.dumps({**sample_gt, "name": f"{prefix}_dev_1", "split": "test"}),
                    encoding="utf-8",
                )
                with pytest.raises(ValueError, match="Split leakage guard"):
                    import_samples_from_dir(db, leak_dir, default_split="test")

        # Evaluate all 5 variants on test split (filter eval_samples to our prefix for clean assertion)
        with SessionLocal() as db:
            # Temporarily verify all 5 variants execute and write EvalRun / EvalResult rows
            summaries = []
            for variant in VARIANT_CONFIGS:
                with db.begin():
                    run_rec, summary = evaluate_variant(
                        db,
                        variant=variant,
                        split="test",
                        llm=llm,
                        ocr_provider=ocr,
                        embedder=fake_embedder,
                    )
                    created_run_ids.append(run_rec.id)
                    summaries.append(summary)

                    res_rows = db.scalars(
                        select(EvalResult).where(EvalResult.run_id == run_rec.id)
                    ).all()
                    assert len(res_rows) >= 2

            # Verify LLM caching: rerunning baseline_single_shot uses cached responses (0 new calls)
            calls_before = len(mock_client.calls)
            with db.begin():
                run_cached, summary_cached = evaluate_variant(
                    db,
                    variant="baseline_single_shot",
                    split="test",
                    llm=llm,
                    ocr_provider=ocr,
                    embedder=fake_embedder,
                )
                created_run_ids.append(run_cached.id)
            assert len(mock_client.calls) == calls_before
            assert summary_cached.mean_cost_usd == Decimal("0.00000")

            # Export results + confusion matrix
            export_dir = tmp_path / "exports"
            export_results_csv(summaries, export_dir / "results.csv")
            export_results_markdown(summaries, export_dir / "results.md")
            export_confusion_matrix_csv(summaries[-1].confusion_matrix, export_dir / "cm.csv")
            assert (export_dir / "results.csv").exists()
            assert (export_dir / "results.md").exists()
            assert (export_dir / "cm.csv").exists()

            # Learning curve simulation on dev samples (sequential, zero leakage)
            with SessionLocal() as lc_db:
                with lc_db.begin():
                    dev_rows = lc_db.scalars(
                        select(EvalSample)
                        .where(EvalSample.name.in_([f"{prefix}_dev_1", f"{prefix}_dev_2"]))
                        .order_by(EvalSample.name.asc())
                    ).all()
                    lc = run_memory_learning_curve(
                        lc_db,
                        dev_rows,
                        llm=llm,
                        ocr_provider=ocr,
                        embedder=fake_embedder,
                        output_dir=export_dir,
                    )
            assert [pt.docs_seen_in_memory for pt in lc.points] == [0, 1]
            assert (export_dir / "learning_curve.svg").exists()
            assert "<svg" in lc.svg_text

        # Verify CLI invocation (`python -m app.eval.run --variant classical --split test`)
        cli_proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "app.eval.run",
                "--variant",
                "classical",
                "--split",
                "test",
                "--export-dir",
                str(tmp_path / "cli_out"),
            ],
            cwd=str(Path(__file__).resolve().parents[1]),
            capture_output=True,
            text=True,
            check=False,
        )
        assert cli_proc.returncode == 0, cli_proc.stderr
        assert "classical" in cli_proc.stdout
        assert (tmp_path / "cli_out" / "results_test.csv").exists()

        # Clean up CLI-created EvalRun as well
        with SessionLocal() as db:
            with db.begin():
                cli_runs = db.scalars(
                    select(EvalRun).where(EvalRun.name == "classical:test")
                ).all()
                for r in cli_runs:
                    if r.id not in created_run_ids:
                        created_run_ids.append(r.id)
    finally:
        with SessionLocal() as db:
            with db.begin():
                if created_run_ids:
                    db.execute(delete(EvalResult).where(EvalResult.run_id.in_(created_run_ids)))
                    db.execute(delete(EvalRun).where(EvalRun.id.in_(created_run_ids)))
                db.execute(
                    delete(EvalSample).where(EvalSample.name.in_(created_sample_names))
                )
