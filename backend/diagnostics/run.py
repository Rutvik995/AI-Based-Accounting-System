from __future__ import annotations

import argparse
import hashlib
import json
import shutil
import time
from datetime import date, datetime, timezone
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import ExifTags, Image

from app.core.config import settings
from app.core.scrubber import scrub_data, scrub_text
from app.models.entities import Account, Document, Extraction
from app.models.enums import DocType
from app.prompts import load_prompt
from app.schemas.extraction import (
    BankStatement,
    Cheque,
    Classification,
    ExpenseList,
    InvoiceOrReceipt,
)
from app.services.confidence import ConfidenceWeights, compute_overall_confidence
from app.services.ocr import OCRProvider, RapidOCRProvider
from app.services.preprocess import MAX_PAGES_PER_LLM_REQUEST, preprocess_document
from app.validators.runner import run_validators_for_extraction
from diagnostics.experiments import (
    SampleSpec,
    estimate_experiment_budget,
    run_experiments_suite,
)
from diagnostics.llm_tracer import DiagnosticLLMRunner, TracedLLMCall
from diagnostics.report import (
    generate_worst_failure_composites,
    write_diagnosis_markdown,
    write_experiments_csv,
    write_summary_csv,
)
from diagnostics.smoke_test import run_model_smoke_test
from diagnostics.taxonomy import (
    classify_failure_stage,
    compare_fields_to_ground_truth,
    is_infra_error,
)

SUPPORTED_SAMPLE_EXTS = {".png", ".jpg", ".jpeg", ".pdf"}

_DIR_TO_DEFAULT_TYPE = {
    "cheque": DocType.CHEQUE,
    "receipt": DocType.RECEIPT,
    "invoice": DocType.INVOICE,
    "statement": DocType.BANK_STATEMENT,
    "bank_statement": DocType.BANK_STATEMENT,
    "expense_list": DocType.EXPENSE_LIST,
}

_SCHEMA_BY_TYPE: dict[DocType, tuple[str, type[Any]]] = {
    DocType.INVOICE: ("extract_invoice_v1", InvoiceOrReceipt),
    DocType.RECEIPT: ("extract_invoice_v1", InvoiceOrReceipt),
    DocType.CHEQUE: ("extract_cheque_v1", Cheque),
    DocType.BANK_STATEMENT: ("extract_bank_statement_v1", BankStatement),
    DocType.EXPENSE_LIST: ("extract_expense_list_v1", ExpenseList),
}


def discover_samples(samples_dir: Path) -> list[SampleSpec]:
    """Scan diagnostics/samples/** for image/PDF + matching .json ground truth files."""
    root = Path(samples_dir)
    if not root.exists():
        return []

    found: list[SampleSpec] = []
    for path in sorted(root.rglob("*")):
        if not path.is_file() or path.suffix.lower() not in SUPPORTED_SAMPLE_EXTS:
            continue
        json_path = path.with_suffix(".json")
        if not json_path.exists():
            continue

        raw_gt = json.loads(json_path.read_text(encoding="utf-8-sig"))
        folder_guess = _DIR_TO_DEFAULT_TYPE.get(path.parent.name.lower())
        raw_dtype = str(raw_gt.get("doc_type") or (folder_guess.value if folder_guess else "unknown")).lower()
        if raw_dtype == "statement":
            raw_dtype = "bank_statement"
        expected_type = DocType(raw_dtype)

        gt_fields = dict(raw_gt.get("fields") or {})
        rel = path.relative_to(root).with_suffix("")
        sample_id = "__".join(rel.parts)

        is_synthetic = bool(raw_gt.get("is_synthetic", False))
        source = str(raw_gt.get("source") or ("synthetic" if is_synthetic else "real")).lower()
        found.append(
            SampleSpec(
                sample_id=sample_id,
                file_path=path,
                json_path=json_path,
                expected_doc_type=expected_type,
                ground_truth_fields=gt_fields,
                reference_date=raw_gt.get("reference_date"),
                actual_outcome_note=raw_gt.get("actual_outcome_note"),
                is_synthetic=is_synthetic,
                source=source,
                is_control=bool(raw_gt.get("is_control", False)),
            )
        )
    return found


def _inspect_original_metadata(file_path: Path, page_count_rendered: int) -> dict[str, Any]:
    size_kb = round(file_path.stat().st_size / 1024.0, 2)
    meta: dict[str, Any] = {
        "file_type": file_path.suffix.lower().lstrip("."),
        "size_kb": size_kb,
        "width": None,
        "height": None,
        "dpi": None,
        "exif_orientation": None,
        "page_count": page_count_rendered,
    }
    if file_path.suffix.lower() != ".pdf":
        try:
            with Image.open(file_path) as im:
                meta["width"], meta["height"] = im.size
                dpi = im.info.get("dpi")
                meta["dpi"] = [round(float(x), 1) for x in dpi] if dpi else None
                exif = im.getexif()
                ori_tag = next((k for k, v in ExifTags.TAGS.items() if v == "Orientation"), 274)
                meta["exif_orientation"] = exif.get(ori_tag) if exif else None
        except Exception:
            pass
    return meta


def _check_gt_in_ocr(gt_fields: dict[str, Any], ocr_text: str) -> dict[str, bool]:
    low = (ocr_text or "").lower()
    checks: dict[str, bool] = {}
    for k, v in gt_fields.items():
        if v is None or isinstance(v, (list, dict, bool)):
            continue
        val_str = str(v).strip().lower()
        if not val_str:
            continue
        checks[k] = val_str in low or val_str.replace(",", "") in low.replace(",", "")
    return checks


def _write_json(path: Path, payload: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    scrubbed = scrub_data(payload)
    path.write_text(json.dumps(scrubbed, indent=2, default=str), encoding="utf-8")


def diagnose_sample(
    sample: SampleSpec,
    *,
    out_dir: Path,
    runner: DiagnosticLLMRunner,
    ocr_provider: OCRProvider,
    vision_model: str,
    default_reference_date: str,
) -> dict[str, Any]:
    """Run every pipeline stage on one sample and save full forensic artifacts."""
    sample_out = out_dir / "samples" / sample.sample_id
    pages_out = sample_out / "pages"
    pages_out.mkdir(parents=True, exist_ok=True)

    trace: list[dict[str, Any]] = []
    sha256 = hashlib.sha256(sample.file_path.read_bytes()).hexdigest()
    ref_date_str = sample.reference_date or default_reference_date
    ref_date = date.fromisoformat(ref_date_str)

    # Stage 1: Preprocessing
    t0 = time.perf_counter()
    prep_error: str | None = None
    sent_pages: list[Path] = []
    sent_images_info: list[dict[str, Any]] = []
    try:
        prep = preprocess_document(
            sample.file_path,
            output_dir=pages_out,
            include_ocr_variant=False,
        )
        sent_pages = prep.page_paths
        for p in sent_pages:
            with Image.open(p) as pim:
                sent_images_info.append(
                    {
                        "path": str(p),
                        "width": pim.width,
                        "height": pim.height,
                        "size_kb": round(p.stat().st_size / 1024.0, 2),
                    }
                )
        trace.append(
            {
                "stage": "preprocess",
                "status": "ok",
                "duration_ms": int((time.perf_counter() - t0) * 1000),
                "output_summary": {"page_count": len(sent_pages), "images": sent_images_info},
            }
        )
    except Exception as exc:
        prep_error = scrub_text(str(exc))
        trace.append(
            {
                "stage": "preprocess",
                "status": "error",
                "duration_ms": int((time.perf_counter() - t0) * 1000),
                "error": prep_error,
            }
        )

    # Copy original/thumbnail for worst_failures visual comparison without holding raw sensitive full-res
    orig_preview_path = sample_out / f"original_preview{sample.file_path.suffix.lower()}"
    if sample.file_path.suffix.lower() != ".pdf" and not orig_preview_path.exists():
        shutil.copy2(sample.file_path, orig_preview_path)
    elif sent_pages:
        orig_preview_path = sent_pages[0]

    orig_meta = _inspect_original_metadata(sample.file_path, max(1, len(sent_pages)))
    orig_meta.update(
        {
            "sample_id": sample.sample_id,
            "filename": sample.file_path.name,
            "expected_doc_type": sample.expected_doc_type.value,
            "reference_date": ref_date_str,
            "is_synthetic": sample.is_synthetic,
            "source": sample.source,
            "is_control": sample.is_control,
            "actual_outcome_note": sample.actual_outcome_note,
            "sent_images": sent_images_info,
        }
    )
    _write_json(sample_out / "metadata.json", orig_meta)

    # Stage 2: Classifier
    cls_prompt, cls_ver = load_prompt("classify_v1")
    cls_call: TracedLLMCall | None = None
    pred_doc_type = DocType.UNKNOWN
    cls_conf = 0.0
    cls_reason = ""
    errors: list[str] = []
    if prep_error:
        errors.append(prep_error)

    if sent_pages:
        cls_call = runner.call_traced(
            cache_key_id=sha256,
            prompt_text=cls_prompt,
            prompt_version=cls_ver,
            schema=Classification,
            model_name=vision_model,
            image_paths=sent_pages[:MAX_PAGES_PER_LLM_REQUEST],
            experiment_tag="baseline_cls",
        )
        if cls_call.parsed_model is not None:
            pred_doc_type = cls_call.parsed_model.doc_type
            cls_conf = float(cls_call.parsed_model.confidence)
            cls_reason = cls_call.parsed_model.reason
        if cls_call.api_error:
            errors.append(f"classify API error: {cls_call.api_error}")
        elif cls_call.schema_errors and cls_call.parsed_model is None:
            errors.append(f"classify schema error: {cls_call.schema_errors[-1]}")

        trace.append(
            {
                "stage": "classify",
                "status": "error" if (cls_call.api_error or cls_call.parsed_model is None) else ("retry" if cls_call.retries else "ok"),
                "duration_ms": cls_call.latency_ms,
                "tokens_in": cls_call.tokens_in,
                "tokens_out": cls_call.tokens_out,
                "cache_hit": cls_call.cache_hit,
                "output_summary": {"doc_type": pred_doc_type.value, "confidence": cls_conf, "reason": cls_reason},
                "error": cls_call.api_error or (cls_call.schema_errors[-1] if cls_call.schema_errors else None),
            }
        )

    _write_json(
        sample_out / "classifier.json",
        {
            "prompt_text": cls_prompt,
            "prompt_version": cls_ver,
            "model_name": vision_model,
            "temperature": cls_call.temperature if cls_call else 0.0,
            "response_format": cls_call.response_format if cls_call else {"type": "json_object"},
            "raw_response": cls_call.raw_response if cls_call else None,
            "parsed": cls_call.parsed_json if cls_call else None,
            "doc_type": pred_doc_type.value,
            "confidence": cls_conf,
            "reason": cls_reason,
            "schema_errors": cls_call.schema_errors if cls_call else [],
            "retries": cls_call.retries if cls_call else 0,
            "tokens_in": cls_call.tokens_in if cls_call else 0,
            "tokens_out": cls_call.tokens_out if cls_call else 0,
            "reasoning_tokens": cls_call.reasoning_tokens if cls_call else 0,
            "finish_reason": cls_call.finish_reason if cls_call else None,
            "latency_ms": cls_call.latency_ms if cls_call else 0,
            "cache_hit": cls_call.cache_hit if cls_call else False,
            "api_error": cls_call.api_error if cls_call else prep_error,
            "hit_429": cls_call.hit_429 if cls_call else False,
        },
    )

    # Stage 3: Extractor
    ext_call: TracedLLMCall | None = None
    ext_fields: dict[str, Any] = {}
    ext_schema_errs: list[str] = []
    if sent_pages and pred_doc_type in _SCHEMA_BY_TYPE:
        pname, schema_cls = _SCHEMA_BY_TYPE[pred_doc_type]
        ep_text, ep_ver = load_prompt(pname)
        ext_call = runner.call_traced(
            cache_key_id=f"{sha256}:p1",
            prompt_text=ep_text,
            prompt_version=ep_ver,
            schema=schema_cls,
            model_name=vision_model,
            image_paths=sent_pages[:MAX_PAGES_PER_LLM_REQUEST],
            experiment_tag="baseline_ext",
        )
        if ext_call.parsed_model is not None:
            ext_fields = ext_call.parsed_model.model_dump(mode="json")
        ext_schema_errs = list(ext_call.schema_errors)
        if ext_call.api_error:
            errors.append(f"extract API error: {ext_call.api_error}")
        elif ext_schema_errs and ext_call.parsed_model is None:
            errors.append(f"extract schema error: {ext_schema_errs[-1]}")

        trace.append(
            {
                "stage": "extract",
                "status": "error" if (ext_call.api_error or ext_call.parsed_model is None) else ("retry" if ext_call.retries else "ok"),
                "duration_ms": ext_call.latency_ms,
                "tokens_in": ext_call.tokens_in,
                "tokens_out": ext_call.tokens_out,
                "cache_hit": ext_call.cache_hit,
                "output_summary": {"fields_extracted": sorted(ext_fields.keys())},
                "error": ext_call.api_error or (ext_schema_errs[-1] if ext_schema_errs else None),
            }
        )
        _write_json(
            sample_out / "extractor.json",
            {
                "prompt_text": ep_text,
                "prompt_version": ep_ver,
                "model_name": vision_model,
                "temperature": ext_call.temperature,
                "response_format": ext_call.response_format,
                "raw_response": ext_call.raw_response,
                "parsed": ext_fields,
                "schema_errors": ext_schema_errs,
                "retries": ext_call.retries,
                "tokens_in": ext_call.tokens_in,
                "tokens_out": ext_call.tokens_out,
                "reasoning_tokens": ext_call.reasoning_tokens,
                "finish_reason": ext_call.finish_reason,
                "latency_ms": ext_call.latency_ms,
                "cache_hit": ext_call.cache_hit,
                "api_error": ext_call.api_error,
                "hit_429": ext_call.hit_429,
            },
        )
    else:
        _write_json(sample_out / "extractor.json", {"skipped": True, "reason": f"doc_type={pred_doc_type.value}"})

    # Stage 4: RapidOCR
    t_ocr = time.perf_counter()
    ocr_lines_out: list[dict[str, Any]] = []
    ocr_text = ""
    mean_ocr_conf = 0.0
    if sent_pages:
        try:
            all_confs: list[float] = []
            text_chunks: list[str] = []
            for p in sent_pages:
                ocr_res = ocr_provider.extract_text(p)
                page_txt = ocr_res.full_text
                if page_txt:
                    text_chunks.append(page_txt)
                for ln in ocr_res.lines:
                    all_confs.append(float(ln.confidence))
                    ocr_lines_out.append({"text": ln.text, "confidence": round(float(ln.confidence), 4)})
            ocr_text = "\n".join(text_chunks)
            mean_ocr_conf = round(sum(all_confs) / len(all_confs), 4) if all_confs else 0.0
            trace.append(
                {
                    "stage": "ocr_crosscheck",
                    "status": "ok",
                    "duration_ms": int((time.perf_counter() - t_ocr) * 1000),
                    "output_summary": {"line_count": len(ocr_lines_out), "mean_conf": mean_ocr_conf},
                }
            )
        except Exception as exc:
            errors.append(f"ocr error: {exc}")
            trace.append(
                {
                    "stage": "ocr_crosscheck",
                    "status": "error",
                    "duration_ms": int((time.perf_counter() - t_ocr) * 1000),
                    "error": scrub_text(str(exc)),
                }
            )

    gt_in_ocr = _check_gt_in_ocr(sample.ground_truth_fields, ocr_text)
    _write_json(
        sample_out / "ocr.json",
        {
            "full_text": ocr_text,
            "line_count": len(ocr_lines_out),
            "mean_confidence": mean_ocr_conf,
            "ground_truth_present_in_ocr": gt_in_ocr,
            "lines": ocr_lines_out[:200],
        },
    )

    # Stage 5: Validators + Confidence
    t_val = time.perf_counter()
    synthetic_doc = Document(
        org_id="00000000-0000-0000-0000-000000000000",
        file_path=str(sample.file_path),
        original_filename=sample.file_path.name,
        mime_type="image/jpeg",
        sha256=sha256,
        page_count=max(1, len(sent_pages)),
        doc_type=pred_doc_type,
        doc_type_confidence=Decimal(f"{cls_conf:.3f}"),
    )
    synthetic_ext = Extraction(
        document_id=synthetic_doc.id,
        version=1,
        fields=ext_fields,
        uncertain_fields=list(ext_fields.get("uncertain_fields") or []),
    )
    val_results, ocr_score = run_validators_for_extraction(
        synthetic_doc,
        synthetic_ext,
        db=None,
        ocr_text=ocr_text,
        today=ref_date,
    )
    weights = ConfidenceWeights()
    uncertain = list(synthetic_ext.uncertain_fields or [])
    overall_conf = compute_overall_confidence(
        classifier_confidence=cls_conf,
        validation_results=val_results,
        ocr_agreement_score=ocr_score,
        uncertain_fields=uncertain,
        weights=weights,
    )
    all_val_ok = bool(val_results) and all(v.get("passed") for v in val_results)
    if errors or pred_doc_type in (DocType.UNKNOWN, DocType.CHEQUE, DocType.BANK_STATEMENT, DocType.EXPENSE_LIST):
        decision = "needs_review"
        decision_reason = errors[0] if errors else f"Mandatory review policy for {pred_doc_type.value}"
    elif all_val_ok and float(overall_conf) >= settings.AUTO_POST_THRESHOLD:
        decision = "auto_post"
        decision_reason = f"All validators passed and confidence {overall_conf} >= {settings.AUTO_POST_THRESHOLD}"
    else:
        decision = "needs_review"
        decision_reason = f"Validators passed={all_val_ok}, confidence={overall_conf}"

    trace.append(
        {
            "stage": "validate_and_gate",
            "status": "ok" if all_val_ok else "error",
            "duration_ms": int((time.perf_counter() - t_val) * 1000),
            "output_summary": {"overall_confidence": str(overall_conf), "decision": decision, "reason": decision_reason},
        }
    )

    _write_json(
        sample_out / "validation.json",
        {
            "validation_results": val_results,
            "confidence_breakdown": {
                "classifier_confidence": cls_conf,
                "ocr_agreement_score": ocr_score,
                "uncertain_fields_count": len(uncertain),
                "weights": {
                    "classifier": weights.classifier,
                    "validators": weights.validators,
                    "ocr_agreement": weights.ocr_agreement,
                    "certainty": weights.certainty,
                },
                "overall_confidence": str(overall_conf),
            },
            "decision": decision,
            "decision_reason": decision_reason,
        },
    )

    # Stage 6: Ground-truth comparison & failure classification (A..K)
    field_comps = compare_fields_to_ground_truth(sample.ground_truth_fields, ext_fields)
    all_schema_errs = (cls_call.schema_errors if cls_call and cls_call.parsed_model is None else []) + (
        ext_schema_errs if ext_call and ext_call.parsed_model is None else []
    )
    raw_texts = [
        x for x in (cls_call.raw_response if cls_call else None, ext_call.raw_response if ext_call else None) if x
    ]
    finish_reasons = [
        c.finish_reason for c in (cls_call, ext_call) if c is not None and c.finish_reason is not None
    ]
    is_labeled = sample.expected_doc_type != DocType.UNKNOWN
    if is_labeled:
        failure = classify_failure_stage(
            expected_doc_type=sample.expected_doc_type.value,
            predicted_doc_type=pred_doc_type.value,
            errors=errors,
            schema_errors=all_schema_errs,
            ocr_text=ocr_text,
            field_comparisons=field_comps,
            validation_results=val_results,
            raw_llm_responses=raw_texts,
            finish_reasons=finish_reasons,
            image_width=int(orig_meta.get("width") or 0),
            image_height=int(orig_meta.get("height") or 0),
        )
    elif errors and is_infra_error(" | ".join(errors)):
        failure = classify_failure_stage(
            expected_doc_type=sample.expected_doc_type.value,
            predicted_doc_type=pred_doc_type.value,
            errors=errors,
            schema_errors=all_schema_errs,
            ocr_text=ocr_text,
            field_comparisons=field_comps,
            validation_results=val_results,
            raw_llm_responses=raw_texts,
            finish_reasons=finish_reasons,
            image_width=int(orig_meta.get("width") or 0),
            image_height=int(orig_meta.get("height") or 0),
        )
    else:
        failure = None

    failure_dict = (
        {
            "code": failure.code,
            "name": failure.name,
            "evidence": failure.evidence,
            "is_infra": failure.is_infra,
        }
        if failure
        else None
    )

    _write_json(
        sample_out / "comparison.json",
        {
            "expected_doc_type": sample.expected_doc_type.value,
            "predicted_doc_type": pred_doc_type.value,
            "doc_type_correct": pred_doc_type == sample.expected_doc_type,
            "field_comparisons": field_comps,
            "primary_failure": failure_dict,
        },
    )
    _write_json(sample_out / "agent_events.json", trace)

    return {
        "sample_id": sample.sample_id,
        "filename": sample.file_path.name,
        "file_path": str(sample.file_path),
        "original_preview_path": str(orig_preview_path),
        "sent_page_paths": [str(p) for p in sent_pages],
        "expected_doc_type": sample.expected_doc_type.value,
        "predicted_doc_type": pred_doc_type.value,
        "doc_type_correct": pred_doc_type == sample.expected_doc_type,
        "is_synthetic": sample.is_synthetic,
        "source": sample.source,
        "is_control": sample.is_control,
        "extracted_fields": ext_fields,
        "ocr_text": ocr_text,
        "field_comparisons": field_comps,
        "failure": failure_dict,
        "decision": decision,
        "overall_confidence": str(overall_conf),
        "schema_failures": len(all_schema_errs),
        "api_errors": sum(1 for e in errors if is_infra_error(e)),
        "tokens_in": (cls_call.tokens_in if cls_call else 0) + (ext_call.tokens_in if ext_call else 0),
        "tokens_out": (cls_call.tokens_out if cls_call else 0) + (ext_call.tokens_out if ext_call else 0),
        "reasoning_tokens": (cls_call.reasoning_tokens if cls_call else 0)
        + (ext_call.reasoning_tokens if ext_call else 0),
        "finish_reasons": "|".join(finish_reasons),
        "latency_ms": (cls_call.latency_ms if cls_call else 0) + (ext_call.latency_ms if ext_call else 0),
        "artifact_dir": str(sample_out),
    }


def run_diagnostics(
    *,
    samples_dir: Path,
    out_dir: Path,
    experiments: list[str] | None = None,
    reference_date: str = "2026-12-17",
    vision_model: str | None = None,
    text_model: str | None = None,
    run_smoke_test: bool = False,
    dry_run_budget: bool = False,
    diagnosis_md_path: Path | None = None,
    runner: DiagnosticLLMRunner | None = None,
    ocr_provider: OCRProvider | None = None,
) -> dict[str, Any]:
    """Run Step 0.5 (optional), Step 1-2 per-sample diagnosis, Step 3 experiments, Step 4 outputs."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    smoke_path = out_dir / "smoke_test.json"
    smoke_report: dict[str, Any] | None = None

    if run_smoke_test:
        smoke_report = run_model_smoke_test(out_dir=out_dir)
    elif smoke_path.exists():
        smoke_report = json.loads(smoke_path.read_text(encoding="utf-8"))

    v_model = (
        vision_model
        or settings.GROQ_VISION_MODEL
        or (smoke_report or {}).get("recommended_vision_model")
        or ""
    )
    t_model = (
        text_model
        or settings.GROQ_TEXT_MODEL
        or (smoke_report or {}).get("recommended_text_model")
        or ""
    )

    samples = discover_samples(Path(samples_dir))
    exp_list = experiments or []

    alt_visions = 0
    if smoke_report:
        alt_visions = sum(
            1
            for m in smoke_report.get("models", [])
            if m.get("accepts_images") and m.get("model_id") != v_model
        )

    budget = estimate_experiment_budget(
        samples,
        exp_list,
        smoke_models_count=0 if smoke_report else 11,
        alt_vision_models_count=alt_visions,
    )
    if dry_run_budget:
        return {"samples": len(samples), "vision_model": v_model, "text_model": t_model, "budget": budget}

    if not samples:
        return {
            "samples": 0,
            "message": f"No image/PDF + .json sample pairs found under {samples_dir}",
            "vision_model": v_model,
            "text_model": t_model,
            "budget": budget,
        }

    if not v_model:
        raise RuntimeError("No working GROQ_VISION_MODEL configured or found from smoke test.")

    llm_runner = runner or DiagnosticLLMRunner(cache_dir=out_dir / ".cache", temperature=0.0)
    ocr = ocr_provider or RapidOCRProvider()

    records: list[dict[str, Any]] = []
    baseline_by_id: dict[str, dict[str, Any]] = {}
    for sample in samples:
        rec = diagnose_sample(
            sample,
            out_dir=out_dir,
            runner=llm_runner,
            ocr_provider=ocr,
            vision_model=v_model,
            default_reference_date=reference_date,
        )
        records.append(rec)
        baseline_by_id[sample.sample_id] = rec

    exp_rows = run_experiments_suite(
        samples=samples,
        baseline_records=baseline_by_id,
        runner=llm_runner,
        vision_model=v_model,
        text_model=t_model or v_model,
        out_dir=out_dir,
        selected_experiments=exp_list,
        smoke_test_report=smoke_report,
    )

    write_summary_csv(records, out_dir / "summary.csv")
    write_experiments_csv(exp_rows, out_dir / "experiments.csv")
    worst_imgs = generate_worst_failure_composites(records, out_dir, limit=10)

    report_dest = diagnosis_md_path or (Path(__file__).resolve().parents[2] / "docs" / "DIAGNOSIS.md")
    write_diagnosis_markdown(
        report_path=report_dest,
        records=records,
        exp_rows=exp_rows,
        smoke_test_report=smoke_report,
        vision_model=v_model,
        text_model=t_model,
        reference_date=reference_date,
        run_date=datetime.now(timezone.utc).isoformat(),
        out_dir=out_dir,
        worst_images=worst_imgs,
    )

    return {
        "samples": len(records),
        "vision_model": v_model,
        "text_model": t_model,
        "summary_csv": str(out_dir / "summary.csv"),
        "experiments_csv": str(out_dir / "experiments.csv"),
        "diagnosis_md": str(report_dest),
        "worst_failure_panels": len(worst_imgs),
        "budget": budget,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run AI accounting pipeline diagnostic harness")
    parser.add_argument("--samples", default="diagnostics/samples", help="Root samples directory")
    parser.add_argument("--out", default="diagnostics/out", help="Output directory")
    parser.add_argument(
        "--experiments",
        default="none",
        help="Comma-separated experiments (E1..E8, 'all', or 'none')",
    )
    parser.add_argument("--reference-date", default="2026-12-17", help="Fixed ISO reference date")
    parser.add_argument("--vision-model", default=None, help="Override Groq vision model")
    parser.add_argument("--text-model", default=None, help="Override Groq text model")
    parser.add_argument("--smoke-test", action="store_true", help="Run Step 0.5 smoke test first")
    parser.add_argument("--dry-run-budget", action="store_true", help="Only print API call and token budget")
    parser.add_argument("--init-templates", action="store_true", help="Create blank GT JSON templates for unlabeled images")
    parser.add_argument("--check-templates", action="store_true", help="Validate GT JSON completeness")
    args = parser.parse_args()

    if args.init_templates:
        from diagnostics.templates import generate_blank_templates

        created = generate_blank_templates(Path(args.samples), reference_date=args.reference_date)
        print(json.dumps({"created_templates": [str(p) for p in created]}, indent=2))
        if not args.check_templates:
            return

    if args.check_templates:
        from diagnostics.templates import validate_sample_templates

        report = validate_sample_templates(Path(args.samples))
        print(json.dumps(scrub_data(report), indent=2))
        return

    if args.experiments.lower() == "none":
        exps: list[str] = []
    elif args.experiments.lower() == "all":
        exps = ["E1", "E2", "E3", "E4", "E5", "E6", "E7", "E8"]
    else:
        exps = [x.strip().upper() for x in args.experiments.split(",") if x.strip()]

    res = run_diagnostics(
        samples_dir=Path(args.samples),
        out_dir=Path(args.out),
        experiments=exps,
        reference_date=args.reference_date,
        vision_model=args.vision_model,
        text_model=args.text_model,
        run_smoke_test=args.smoke_test,
        dry_run_budget=args.dry_run_budget,
    )
    print(json.dumps(scrub_data(res), indent=2))


if __name__ == "__main__":
    main()
