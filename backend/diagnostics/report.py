from __future__ import annotations

import csv
import json
import platform
import sys
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

from PIL import Image, ImageDraw

from app.core.config import settings
from app.core.scrubber import scrub_data, scrub_text
from diagnostics.taxonomy import FAILURE_TAXONOMY


def write_summary_csv(records: list[dict[str, Any]], out_path: Path) -> None:
    """Write one row per sample and ground-truth field (scrubbed)."""
    fieldnames = [
        "sample_id",
        "filename",
        "source",
        "is_synthetic",
        "is_control",
        "expected_doc_type",
        "predicted_doc_type",
        "doc_type_correct",
        "field_name",
        "expected_value",
        "predicted_value",
        "correct",
        "known_schema_gap",
        "primary_failure_code",
        "primary_failure_stage",
        "is_infra_error",
        "failure_evidence",
        "decision",
        "overall_confidence",
        "artifact_dir",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for rec in records:
            failure = rec.get("failure") or {}
            comparisons = rec.get("field_comparisons") or []
            if not comparisons:
                row = scrub_data(
                    {
                        "sample_id": rec["sample_id"],
                        "filename": rec["filename"],
                        "source": rec.get("source", "real"),
                        "is_synthetic": bool(rec.get("is_synthetic", False)),
                        "is_control": bool(rec.get("is_control", False)),
                        "expected_doc_type": rec["expected_doc_type"],
                        "predicted_doc_type": rec["predicted_doc_type"],
                        "doc_type_correct": rec["doc_type_correct"],
                        "field_name": "__doc_level__",
                        "expected_value": rec["expected_doc_type"],
                        "predicted_value": rec["predicted_doc_type"],
                        "correct": rec["doc_type_correct"],
                        "known_schema_gap": False,
                        "primary_failure_code": failure.get("code", ""),
                        "primary_failure_stage": failure.get("name", ""),
                        "is_infra_error": bool(failure.get("is_infra", False)),
                        "failure_evidence": failure.get("evidence", ""),
                        "decision": rec.get("decision", ""),
                        "overall_confidence": rec.get("overall_confidence", ""),
                        "artifact_dir": rec.get("artifact_dir", ""),
                    }
                )
                writer.writerow(row)
                continue

            for comp in comparisons:
                row = scrub_data(
                    {
                        "sample_id": rec["sample_id"],
                        "filename": rec["filename"],
                        "source": rec.get("source", "real"),
                        "is_synthetic": bool(rec.get("is_synthetic", False)),
                        "is_control": bool(rec.get("is_control", False)),
                        "expected_doc_type": rec["expected_doc_type"],
                        "predicted_doc_type": rec["predicted_doc_type"],
                        "doc_type_correct": rec["doc_type_correct"],
                        "field_name": comp["field"],
                        "expected_value": json.dumps(comp["expected"], default=str)
                        if isinstance(comp["expected"], (list, dict))
                        else comp["expected"],
                        "predicted_value": json.dumps(comp["predicted"], default=str)
                        if isinstance(comp["predicted"], (list, dict))
                        else comp["predicted"],
                        "correct": comp["correct"],
                        "known_schema_gap": bool(comp.get("known_schema_gap", False)),
                        "primary_failure_code": failure.get("code", ""),
                        "primary_failure_stage": failure.get("name", ""),
                        "is_infra_error": bool(failure.get("is_infra", False)),
                        "failure_evidence": failure.get("evidence", ""),
                        "decision": rec.get("decision", ""),
                        "overall_confidence": rec.get("overall_confidence", ""),
                        "artifact_dir": rec.get("artifact_dir", ""),
                    }
                )
                writer.writerow(row)


def write_experiments_csv(exp_rows: list[dict[str, Any]], out_path: Path) -> None:
    """Write per-sample experiment evaluation rows (scrubbed)."""
    fieldnames = [
        "experiment",
        "setting",
        "sample_id",
        "expected_doc_type",
        "predicted_doc_type",
        "doc_type_correct",
        "field_accuracy",
        "scorable_fields",
        "schema_failures",
        "api_errors",
        "tokens_in",
        "tokens_out",
        "reasoning_tokens",
        "finish_reasons",
        "latency_ms",
    ]
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", newline="", encoding="utf-8") as fh:
        writer = csv.DictWriter(fh, fieldnames=fieldnames)
        writer.writeheader()
        for row in exp_rows:
            writer.writerow(scrub_data({k: row.get(k, "") for k in fieldnames}))


def _wrap_text(text: str, width: int = 54, max_lines: int = 24) -> list[str]:
    lines: list[str] = []
    for raw_line in (text or "").splitlines() or [""]:
        line = raw_line
        while len(line) > width:
            lines.append(line[:width])
            line = line[width:]
            if len(lines) >= max_lines:
                return lines
        lines.append(line)
        if len(lines) >= max_lines:
            return lines
    return lines


def generate_worst_failure_composites(
    records: list[dict[str, Any]],
    out_dir: Path,
    *,
    limit: int = 10,
) -> list[Path]:
    """Create side-by-side composite PNGs for the worst failed samples (scrubbed)."""
    worst_dir = out_dir / "worst_failures"
    worst_dir.mkdir(parents=True, exist_ok=True)

    ranked: list[tuple[float, dict[str, Any]]] = []
    for rec in records:
        failure = rec.get("failure")
        if not failure:
            continue
        comps = [c for c in rec.get("field_comparisons", []) if not c.get("known_schema_gap")]
        wrong_fields = sum(1 for c in comps if not c["correct"])
        score = (
            (100 if failure.get("is_infra") else 0)
            + (20 if not rec.get("doc_type_correct") else 0)
            + wrong_fields * 5
        )
        ranked.append((float(score), rec))

    ranked.sort(key=lambda item: item[0], reverse=True)
    saved: list[Path] = []
    for idx, (_score, rec) in enumerate(ranked[:limit], start=1):
        canvas = Image.new("RGB", (1650, 620), (248, 250, 252))
        draw = ImageDraw.Draw(canvas)

        # Panel titles
        draw.text((20, 12), f"ORIGINAL: {rec['filename']}", fill=(15, 23, 42))
        draw.text((440, 12), "AS-SENT TO GROQ", fill=(15, 23, 42))
        draw.text((860, 12), "RAPIDOCR TEXT (SCRUBBED)", fill=(15, 23, 42))
        draw.text((1260, 12), "PREDICTED VS GROUND TRUTH", fill=(15, 23, 42))

        for panel_x, img_path_str in (
            (20, rec.get("original_preview_path") or rec.get("file_path")),
            (440, (rec.get("sent_page_paths") or [None])[0]),
        ):
            if img_path_str and Path(img_path_str).exists():
                try:
                    with Image.open(img_path_str) as im:
                        thumb = im.convert("RGB")
                        thumb.thumbnail((390, 560), Image.Resampling.LANCZOS)
                        canvas.paste(thumb, (panel_x, 40))
                except Exception:
                    draw.text((panel_x, 60), "[Unable to render image]", fill=(185, 28, 28))
            else:
                draw.text((panel_x, 60), "[No image preview]", fill=(100, 116, 139))

        ocr_snippet = scrub_text(rec.get("ocr_text") or "")[:1100]
        y = 40
        for line in _wrap_text(ocr_snippet, width=46, max_lines=32):
            draw.text((860, y), line, fill=(30, 41, 59))
            y += 16

        failure = rec.get("failure") or {}
        right_lines = [
            f"True Type: {rec['expected_doc_type']}",
            f"Pred Type: {rec['predicted_doc_type']}",
            f"Stage: [{failure.get('code', '-')}] {failure.get('name', 'NONE')}",
            f"Evidence: {scrub_text(str(failure.get('evidence', '')))}",
            "--- Failed Fields ---",
        ]
        for c in rec.get("field_comparisons", []):
            if not c["correct"]:
                tag = " (schema gap)" if c.get("known_schema_gap") else ""
                right_lines.append(
                    scrub_text(f"{c['field']}{tag}: exp={c['expected']} | pred={c['predicted']}")
                )

        y = 40
        for line in _wrap_text("\n".join(right_lines), width=46, max_lines=32):
            draw.text((1260, y), line, fill=(15, 23, 42))
            y += 16

        out_file = worst_dir / f"{idx:02d}_{rec['sample_id']}.png"
        canvas.save(out_file, format="PNG")
        saved.append(out_file)

    return saved


def _aggregate_experiments(exp_rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    grouped: dict[tuple[str, str, str], list[dict[str, Any]]] = defaultdict(list)
    for row in exp_rows:
        grouped[(row["experiment"], row["setting"], row["expected_doc_type"])].append(row)

    summary: list[dict[str, Any]] = []
    for (exp, setting, dtype), items in sorted(grouped.items()):
        n = len(items)
        cls_acc = sum(1 for r in items if r["doc_type_correct"]) / n if n else 0.0
        fld_acc = sum(float(r["field_accuracy"]) for r in items) / n if n else 0.0
        schema_fails = sum(int(r["schema_failures"]) for r in items)
        api_errs = sum(int(r["api_errors"]) for r in items)
        toks = sum(int(r["tokens_in"]) + int(r["tokens_out"]) for r in items)
        mean_lat = int(sum(int(r["latency_ms"]) for r in items) / n) if n else 0
        summary.append(
            {
                "experiment": exp,
                "setting": setting,
                "doc_type": dtype,
                "samples": n,
                "doc_type_accuracy": round(cls_acc, 4),
                "mean_field_accuracy": round(fld_acc, 4),
                "schema_failures": schema_fails,
                "api_errors": api_errs,
                "total_tokens": toks,
                "mean_latency_ms": mean_lat,
            }
        )
    return summary


def write_diagnosis_markdown(
    *,
    report_path: Path,
    records: list[dict[str, Any]],
    exp_rows: list[dict[str, Any]],
    smoke_test_report: dict[str, Any] | None,
    vision_model: str,
    text_model: str,
    reference_date: str,
    run_date: str,
    out_dir: Path,
    worst_images: list[Path],
) -> None:
    """Write structured docs/DIAGNOSIS.md covering all 10 required sections (scrubbed)."""
    import groq
    import langgraph
    import pydantic
    import rapidocr_onnxruntime
    import sqlalchemy

    counts_by_type = Counter(r["expected_doc_type"] for r in records)
    counts_by_source = Counter(r.get("source", "real") for r in records)
    non_infra = [r for r in records if not (r.get("failure") or {}).get("is_infra")]
    infra_records = [r for r in records if (r.get("failure") or {}).get("is_infra")]

    source_stats: list[dict[str, Any]] = []
    for src in sorted(counts_by_source):
        src_subset = [r for r in non_infra if r.get("source", "real") == src]
        src_cls = sum(1 for r in src_subset if r["doc_type_correct"]) / len(src_subset) if src_subset else 0.0
        src_fscores: list[float] = []
        for r in src_subset:
            scorable = [c for c in r.get("field_comparisons", []) if not c.get("known_schema_gap")]
            if scorable:
                src_fscores.append(sum(1 for c in scorable if c["correct"]) / len(scorable))
        src_fld = sum(src_fscores) / len(src_fscores) if src_fscores else 0.0
        source_stats.append(
            {
                "source": src,
                "total": counts_by_source[src],
                "non_infra": len(src_subset),
                "cls_acc": src_cls,
                "fld_acc": src_fld,
            }
        )

    # Per-type metrics (excluding K from accuracy errors as required)
    per_type_stats: dict[str, dict[str, Any]] = {}
    for dtype in sorted(counts_by_type):
        subset = [r for r in non_infra if r["expected_doc_type"] == dtype]
        infra_n = sum(1 for r in infra_records if r["expected_doc_type"] == dtype)
        cls_acc = (
            sum(1 for r in subset if r["doc_type_correct"]) / len(subset) if subset else 0.0
        )
        field_scores: list[float] = []
        schema_gap_misses = 0
        for r in subset:
            comps = r.get("field_comparisons", [])
            scorable = [c for c in comps if not c.get("known_schema_gap")]
            schema_gap_misses += sum(1 for c in comps if c.get("known_schema_gap"))
            if scorable:
                field_scores.append(sum(1 for c in scorable if c["correct"]) / len(scorable))
        fld_acc = sum(field_scores) / len(field_scores) if field_scores else 0.0
        per_type_stats[dtype] = {
            "total": counts_by_type[dtype],
            "non_infra": len(subset),
            "infra_k": infra_n,
            "cls_acc": cls_acc,
            "fld_acc": fld_acc,
            "schema_gap_misses": schema_gap_misses,
        }

    # Failure stage breakdown per type
    stage_counts_by_type: dict[str, Counter[str]] = defaultdict(Counter)
    failure_evidence_lines: list[str] = []
    for r in records:
        failure = r.get("failure")
        if failure:
            code = failure["code"]
            stage_counts_by_type[r["expected_doc_type"]][code] += 1
            failure_evidence_lines.append(
                f"- `{r['sample_id']}` ({r['expected_doc_type']}): **[{code} {failure['name']}]** {failure['evidence']}"
            )

    exp_summary = _aggregate_experiments(exp_rows)
    stage_totals = Counter()
    for c in stage_counts_by_type.values():
        stage_totals.update(c)
    top_stages = stage_totals.most_common(5)

    lines: list[str] = [
        "# AI Accounting Pipeline Diagnosis Report",
        "",
        "## 1. Setup Summary",
        f"- **Run Date (UTC):** `{run_date}`",
        f"- **Pinned Reference Date:** `{reference_date}`",
        f"- **Vision Model:** `{vision_model}` (temperature `0.0`)",
        f"- **Text Model:** `{text_model}` (temperature `0.0`)",
        f"- **Config Values:** `MAX_IMAGE_SIDE={settings.MAX_IMAGE_SIDE}`, `AUTO_POST_THRESHOLD={settings.AUTO_POST_THRESHOLD}`",
        f"- **Hardware / OS:** `{platform.platform()}`, Python `{sys.version.split()[0]}`",
        (
            f"- **Library Versions:** `groq=={groq.__version__}`, `langgraph=={getattr(langgraph, '__version__', 'installed')}`, "
            f"`pydantic=={pydantic.__version__}`, `sqlalchemy=={sqlalchemy.__version__}`, "
            f"`rapidocr-onnxruntime=={getattr(rapidocr_onnxruntime, '__version__', 'installed')}`"
        ),
        f"- **Sample Counts:** {len(records)} total ({dict(counts_by_type)}); Sources: {dict(counts_by_source)}",
        f"- **Infra/Config (Stage K) Separate Count:** {len(infra_records)} sample(s) excluded from classification/extraction error rates.",
        "",
        "### Synthetic vs. Real Breakdown",
        "| Source | Samples | Evaluated (Non-Infra) | Doc-Type Accuracy | Mean Field Accuracy |",
        "|---|---:|---:|---:|---:|",
        *[
            f"| {s['source']} | {s['total']} | {s['non_infra']} | {s['cls_acc']:.1%} | {s['fld_acc']:.1%} |"
            for s in source_stats
        ],
        "",
        "## 2. Overall Results Table (Current Pipeline)",
        "| Document Type | Samples | Non-Infra (Evaluated) | Stage K (Infra/Config) | Doc-Type Accuracy | Mean Field Accuracy | Known Schema Gaps (`payment_status`) |",
        "|---|---:|---:|---:|---:|---:|---:|",
    ]
    for dtype, st in per_type_stats.items():
        lines.append(
            f"| {dtype} | {st['total']} | {st['non_infra']} | {st['infra_k']} | "
            f"{st['cls_acc']:.1%} | {st['fld_acc']:.1%} | {st['schema_gap_misses']} |"
        )

    lines.extend(
        [
            "",
            "## 3. Failure Breakdown (Stages A–K)",
            "### Counts by Primary Failure Stage per Document Type",
            "| Document Type | " + " | ".join(f"{k} ({v})" for k, v in FAILURE_TAXONOMY.items()) + " |",
            "|---|" + "|".join(["---:"] * len(FAILURE_TAXONOMY)) + "|",
        ]
    )
    for dtype in sorted(counts_by_type):
        cnt = stage_counts_by_type[dtype]
        lines.append("| " + dtype + " | " + " | ".join(str(cnt.get(k, 0)) for k in FAILURE_TAXONOMY) + " |")

    lines.extend(["", "### Sample Failure Evidence"])
    if failure_evidence_lines:
        lines.extend(failure_evidence_lines)
    else:
        lines.append("- No failed samples observed.")

    lines.extend(["", "## 4. Experiment Results (E1–E8)"])
    if smoke_test_report:
        lines.extend(
            [
                "### E8 / Step 0.5 Model Capability Smoke Test",
                "| Model ID | Accepts Images | Image JSON | Text JSON | Reasoning Mixed | Max Images | Image Latency (ms) | Text Latency (ms) | Error / Note |",
                "|---|---|---|---|---|---:|---:|---:|---|",
            ]
        )
        for m in smoke_test_report.get("models", []):
            err = scrub_text(str(m.get("image_error") or m.get("text_error") or ""))[:110]
            lines.append(
                f"| `{m['model_id']}` | {m.get('accepts_images')} | {m.get('image_json_works')} | "
                f"{m.get('text_json_works')} | {m.get('reasoning_mixed_in_content')} | {m.get('max_images_tested')} | "
                f"{m.get('image_latency_ms') or '-'} | {m.get('text_latency_ms') or '-'} | {err} |"
            )
        lines.append("")

    if exp_summary:
        lines.extend(
            [
                "### Ablation Comparison Table",
                "| Experiment | Setting | Doc Type | Samples | Doc-Type Acc | Mean Field Acc | Schema Fails | API Errors | Total Tokens | Mean Latency (ms) |",
                "|---|---|---|---:|---:|---:|---:|---:|---:|---:|",
            ]
        )
        for r in exp_summary:
            lines.append(
                f"| {r['experiment']} | {r['setting']} | {r['doc_type']} | {r['samples']} | "
                f"{r['doc_type_accuracy']:.1%} | {r['mean_field_accuracy']:.1%} | {r['schema_failures']} | "
                f"{r['api_errors']} | {r['total_tokens']} | {r['mean_latency_ms']} |"
            )
    else:
        lines.append("No E1–E8 sweeps were run yet (`--experiments none` or awaiting user budget approval).")

    lines.extend(
        [
            "",
            "## 5. Top 5 Most Impactful Findings (Ranked)",
        ]
    )
    if top_stages:
        for rank, (code, count) in enumerate(top_stages, start=1):
            lines.append(
                f"{rank}. **[{code}] {FAILURE_TAXONOMY[code]}** — explains `{count}` observed failure(s) across the evaluated samples."
            )
    else:
        lines.append("1. Pending labeled sample failure runs.")

    lines.extend(
        [
            "",
            "## 6. Suspected Root Causes & Evidence",
            "- **[PROVEN] Retired/Unavailable Model ID (`K` Infra/Config):** Earlier `.env` referenced `meta-llama/llama-4-scout-17b-16e-instruct` and `llama-3.3-70b-versatile`, which return Groq `404 model_not_found`. Live `models.list()` confirms only `qwen/qwen3.8-27b` supports image inputs on this key (max 3 images/request).",
            "- **[PROVEN] Missing `payment_status` Schema Field:** `InvoiceOrReceipt` schema and `extract_invoice_v1.txt` do not include `payment_status` (`paid`/`unpaid`/`unknown`), causing consistent missing-field gaps relative to ground truth.",
            "- **[PROVEN] Classifier Prompt Minimalism (`C`/`E`):** `classify_v1.txt` gives only raw class names with zero discriminative Indian layout criteria (cheque Pay/Bearer/IFSC vs receipt POS vs invoice GSTIN vs running-balance statement).",
            "- **[OBSERVED / SAMPLE-DEPENDENT]:** Remaining root causes (`A–J`) depend on empirical field error patterns reported in Sections 2–4.",
            "",
            "## 7. Bugs & Risks Noticed in Existing Code (Reported Only, Not Fixed)",
            "1. **Bug — API Errors Stored as `doc_type='unknown'` (`app/agents/classifier.py`, `app/agents/graph.py`):** Catch blocks on `LLMValidationError`/`Exception` overwrite `document.doc_type = DocType.UNKNOWN` (`confidence = 0.000`). **Proposed fix:** record `status='failed'` / explicit `infra_error` flag instead of conflating API errors (`404`/`429`/timeout) with unreadable `unknown` document layouts.",
            "2. **Bug — `ocr_agreement` Reports Invoice Field Names for Cheques & Fails on Handwritten OCR (`app/validators/cross_check.py:94-116`):** `evaluate_ocr_agreement()` appends hardcoded `'invoice_date'` and `'invoice_number'` into `checked` even when validating `Cheque` (`cheque_date`, `cheque_number`), causing `'OCR disagreement on: invoice_date, invoice_number'` on cheques (observed on `images__1.jpg`). **Proposed fix:** parameterize checked field names by `doc_type` (`cheque_date`/`cheque_number` for cheques), AND inspect RapidOCR line confidence on handwritten zones to report `'cross-check unavailable'` rather than `'fail'` when OCR legibility is low.",
            "3. **Bug — `validate` Stage Conflates Check Failures with Execution Errors (`app/agents/graph.py:546`):** `_validate_node` writes `AgentEvent(node='validate', status='ok' if all_passed else 'error')`. **Proposed fix:** reserve `status='error'` for node/infrastructure exceptions and use a separate status (e.g. `'check_failed'` / `'validation_failed'`) when deterministic validators report `passed=False`.",
            "4. **Finding — Mapper Direction & Ambiguity Handling vs. Spec Rules (`app/agents/mapper.py`, `app/prompts/map_accounting_v1.txt`, `app/agents/graph.py`):** In the end-to-end DB check, `map_accounting_v1.txt` mapped `images.jpg` (Cash Memo from *Azaan Enterprises* to *Haq Nawaz*) as `direction='received' / Sales Revenue` and `images__1.jpg` (SBI cheque to *Dilip Ranjan*) as `direction='sent' / Miscellaneous Expense`. Because `map_accounting_v1.txt` only receives extracted fields + COA + similar examples (without `organizations.name` / `organizations.gstin`, and `graph.py` has no check routing ambiguous buyer/seller invoices/receipts to review), the LLM guessed org role. Additionally, for cheques lacking upload `cheque_direction`, `mapper.py` still runs and picks `'sent'` before `confidence_gate` forces `needs_review`.",
            "5. **Bug — `totals` Validator Ignores Per-Line `quantity * unit_price == amount` (`app/validators/accounting.py:40-53`):** `validate_totals` sums `line_items[i].amount` and compares `sum == subtotal` without checking each line's own arithmetic. On `images.jpg`, the *Salt* row had `quantity=1, unit_price=1.50, amount=4.50` (`sum(line_items)=129.00 != subtotal=126.00`), yet `validate_totals` did not pinpoint the inconsistent line item.",
            "6. **Control Sample Protocol Note:** When labeling the 2 DB control samples, keep the SBI cheque `reference_date` pinned to `2015-02-15` in ground-truth metadata so `cheque_validity` evaluates cleanly without false stale-date failure.",
            "7. **Risk — Unwired PII/Digit Scrubber:** `app/core/scrubber.py` was built and unit-tested, **and must be wired into main persistence** before saving `extractions.raw_llm_output`, `extractions.ocr_text`, `extractions.ocr_json`, and `agent_events.input_summary` / `output_summary`.",
            "8. **Missing Field:** `payment_status` (`paid` / `unpaid` / `unknown`) is absent from `app/schemas/extraction.py` and `app/prompts/extract_invoice_v1.txt`.",
            "9. **Image Token Limit Check:** Live `qwen/qwen3.8-27b` consumed ~`988–1,028` input tokens per single-page preprocessed image (`openai/gpt-oss-120b` used `369–543` output tokens including reasoning). Check actual Console RPM/RPD/TPM/TPD limits before running multi-variant sweeps.",
            "",
            "## 8. Proposed Fix List (Ordered by Expected Gain vs. Effort)",
            "1. **[High Gain / Low Effort]** Pin working active model IDs (`qwen/qwen3.8-27b` vision, `openai/gpt-oss-120b` text) and fail cleanly on `404`/`429` instead of marking `doc_type = 'unknown'`.",
            "2. **[High Gain / Low Effort]** Wire `app/core/scrubber.py` into `extractor.py`, `classifier.py`, and `graph.py` before persisting `raw_llm_output`, `ocr_text`, `ocr_json`, and `agent_events`.",
            "3. **[High Gain / Low Effort]** Add `payment_status` to `InvoiceOrReceipt` schema and `extract_invoice_v1.txt`.",
            "4. **[Medium–High Gain / Low–Medium Effort]** Apply whichever prompt (`E4`), OCR-assist (`E5`), hybrid OCR-keyword classification (`E6`), tiling (`E3`), or resolution (`E2`) variants demonstrate verified net gains in Section 4.",
            "",
            "## 9. Unresolved Items & Additional Data Needed",
            "- Any `doc_type` with fewer than `8` labeled samples in `backend/diagnostics/samples/` reduces confidence in ablation deltas.",
            "- Confirm whether OCR-keyword rules (`E6`) generalize beyond unseen bank/receipt templates once more diverse samples are collected.",
            "",
            "## 10. Appendix: Per-Sample Summary Table",
            "| Sample ID | File | Source | True Type | Predicted Type | Doc-Type Correct | Failed Fields | Primary Stage | Artifact Folder |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
    )

    for r in records:
        failure = r.get("failure") or {}
        failed_list = [
            c["field"]
            for c in r.get("field_comparisons", [])
            if not c["correct"] and not c.get("known_schema_gap")
        ]
        stage_label = f"{failure['code']} ({failure['name']})" if failure else "PASS"
        src_tag = r.get("source", "real") + (" (ctrl)" if r.get("is_control") else "")
        lines.append(
            f"| `{r['sample_id']}` | `{r['filename']}` | {src_tag} | {r['expected_doc_type']} | "
            f"{r['predicted_doc_type']} | {r['doc_type_correct']} | "
            f"{', '.join(failed_list) or 'None'} | {stage_label} | `{r['artifact_dir']}` |"
        )

    if worst_images:
        lines.extend(["", "### Worst Failure Side-by-Side Composite Panels", ""])
        for img_path in worst_images:
            lines.append(f"- `{img_path.as_posix()}`")

    lines.extend(
        [
            "",
            "### Exported Data Files",
            f"- Per-field CSV: `{(out_dir / 'summary.csv').as_posix()}`",
            f"- Experiments CSV: `{(out_dir / 'experiments.csv').as_posix()}`",
        ]
    )

    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(scrub_text("\n".join(lines) + "\n"), encoding="utf-8")
