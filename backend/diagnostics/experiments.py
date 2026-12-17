from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path
from typing import Any

from PIL import Image

from app.core.scrubber import scrub_text
from app.models.enums import DocType
from app.prompts import load_prompt
from app.schemas.extraction import (
    BankStatement,
    Cheque,
    Classification,
    ExpenseList,
    InvoiceOrReceipt,
)
from app.services.preprocess import DEFAULT_JPEG_QUALITY, fix_exif_orientation, preprocess_document
from diagnostics.llm_tracer import DiagnosticLLMRunner, TracedLLMCall
from diagnostics.taxonomy import compare_fields_to_ground_truth

STRICT_SUFFIX_INSTRUCTIONS = (
    "\n\nSTRICT FIELD-BY-FIELD VERIFICATION RULES:\n"
    "- Inspect every corner of the document carefully before filling null.\n"
    "- Dates in Indian bills/cheques are DD/MM/YYYY -> convert strictly to YYYY-MM-DD.\n"
    "- Never invent digits or copy reference/GSTIN digits into invoice_number or cheque_number.\n"
    "- For cheques: read handwritten/printed payee after 'Pay', rupees in words AND figures separately, "
    "IFSC near branch address, and the 6-digit cheque number at the bottom left (ignore 9-digit MICR routing code).\n"
    "- For statements/expense lists: preserve row order top-to-bottom without merging rows.\n"
)

FEW_SHOT_CLASSIFY_EXAMPLES = (
    "\n\nFEW-SHOT EXAMPLES:\n"
    '- Example cheque: contains bank logo, "Pay ... Or Bearer", "Rupees ... Only", date boxes DDMMYYYY, IFSC, crossed lines -> {"doc_type": "cheque", "confidence": 0.96, "reason": "Bank cheque leaf with Pay line and words/figures box"}\n'
    '- Example tax invoice: contains seller/buyer details, "TAX INVOICE", GSTIN, itemized qty/rate/CGST/SGST -> {"doc_type": "invoice", "confidence": 0.95, "reason": "Formal B2B GST tax invoice"}\n'
    '- Example retail receipt: compact POS/cash memo/bill without formal buyer GSTIN table -> {"doc_type": "receipt", "confidence": 0.92, "reason": "Point-of-sale cash receipt"}\n'
    '- Example bank statement: multi-row table with Date, Particulars/Narration, Debit/Withdrawal, Credit/Deposit, Balance -> {"doc_type": "bank_statement", "confidence": 0.95, "reason": "Bank account transaction statement table"}\n'
    '- Example expense list: handwritten register or simple sheet listing date, item, amount without running bank balance -> {"doc_type": "expense_list", "confidence": 0.91, "reason": "Simple list of income/expense entries"}\n'
)

FEW_SHOT_EXTRACT_BY_TYPE: dict[str, str] = {
    "cheque": (
        "\n\nEXAMPLE OUTPUT:\n"
        '{"payee_name":"PaperMart India","amount_in_figures":25450.00,'
        '"amount_in_words":"Twenty Five Thousand Four Hundred Fifty Only","cheque_date":"2026-12-01",'
        '"bank_name":"HDFC Bank","ifsc":"HDFC0000123","cheque_number":"445566",'
        '"account_last4":"4321","is_crossed":true,"signature_present":true,"uncertain_fields":[]}\n'
    ),
    "invoice": (
        "\n\nEXAMPLE OUTPUT (excerpt):\n"
        '{"vendor_name":"PaperMart India","vendor_gstin":"27AAPFU0939F1ZV","invoice_number":"INV-101",'
        '"invoice_date":"2026-12-01","subtotal":1000.00,"cgst":90.00,"sgst":90.00,"igst":0.00,'
        '"total_tax":180.00,"total_amount":1180.00,"currency":"INR","uncertain_fields":[]}\n'
    ),
    "receipt": (
        "\n\nEXAMPLE OUTPUT (excerpt):\n"
        '{"vendor_name":"City Fuel Station","invoice_number":"RCP-88",'
        '"invoice_date":"2026-12-02","subtotal":500.00,"total_tax":0.00,'
        '"total_amount":500.00,"currency":"INR","payment_method":"cash","uncertain_fields":[]}\n'
    ),
    "bank_statement": (
        "\n\nEXAMPLE OUTPUT:\n"
        '{"account_holder":"Demo Enterprises","period_start":"2026-12-01","period_end":"2026-12-02",'
        '"rows":[{"date":"2026-12-01","description":"NEFT Client Receipt","debit":null,"credit":10000.00,"balance":10000.00},'
        '{"date":"2026-12-02","description":"UPI Tea Corner","debit":250.00,"credit":null,"balance":9750.00}],"uncertain_fields":[]}\n'
    ),
    "expense_list": (
        "\n\nEXAMPLE OUTPUT:\n"
        '{"rows":[{"date":"2026-12-01","description":"Auto Fare","amount":120.00,"direction":"sent"},'
        '{"date":"2026-12-02","description":"Cash Sales","amount":1500.00,"direction":"received"}],"uncertain_fields":[]}\n'
    ),
}

_SCHEMA_MAP: dict[DocType, tuple[str, type[Any]]] = {
    DocType.INVOICE: ("extract_invoice_v1", InvoiceOrReceipt),
    DocType.RECEIPT: ("extract_invoice_v1", InvoiceOrReceipt),
    DocType.CHEQUE: ("extract_cheque_v1", Cheque),
    DocType.BANK_STATEMENT: ("extract_bank_statement_v1", BankStatement),
    DocType.EXPENSE_LIST: ("extract_expense_list_v1", ExpenseList),
}


@dataclass(frozen=True)
class SampleSpec:
    sample_id: str
    file_path: Path
    json_path: Path
    expected_doc_type: DocType
    ground_truth_fields: dict[str, Any]
    reference_date: str | None = None
    actual_outcome_note: str | None = None
    is_synthetic: bool = False
    source: str = "real"
    is_control: bool = False


def ocr_keyword_classify(ocr_text: str) -> tuple[DocType, float, str]:
    """Deterministic keyword classifier for E6 (cheque/statement/invoice/receipt/expense_list)."""
    low = (ocr_text or "").lower()
    if not low.strip():
        return DocType.UNKNOWN, 0.0, "Empty OCR text"

    if any(k in low for k in ("ifsc", "a/c payee", "or bearer", "rupees", "paise only", "cheque no")) or (
        "pay" in low and ("lakh" in low or "crore" in low or "thousand" in low)
    ):
        return DocType.CHEQUE, 0.85, "Matched cheque keywords (IFSC / Pay / Bearer / Rupee words)"

    if (
        "statement of account" in low
        or "account statement" in low
        or ("opening balance" in low and "closing balance" in low)
        or (("debit" in low or "withdrawal" in low) and ("credit" in low or "deposit" in low) and "balance" in low)
    ):
        return DocType.BANK_STATEMENT, 0.85, "Matched bank statement table headers"

    if "tax invoice" in low or "gstin" in low or ("cgst" in low and "sgst" in low) or "igst" in low or "hsn" in low:
        return DocType.INVOICE, 0.82, "Matched GST / tax invoice keywords"

    if any(k in low for k in ("receipt", "cash memo", "pos", "thank you", "bill no", "paid cash")):
        return DocType.RECEIPT, 0.75, "Matched receipt/POS keywords"

    if re.search(r"\b(expense|daily cash|petty cash|income|received|spent)\b", low):
        return DocType.EXPENSE_LIST, 0.70, "Matched expense list register keywords"

    if "invoice" in low or "total" in low:
        return DocType.INVOICE, 0.65, "Matched generic invoice/total keywords"

    return DocType.UNKNOWN, 0.25, "No strong OCR keywords matched"


def prepare_images_for_setting(
    *,
    file_path: Path,
    work_dir: Path,
    preprocess_on: bool,
    max_side: int = 1600,
) -> list[Path]:
    """Generate preprocessed OR raw EXIF-fixed page images at controlled resolution."""
    work_dir.mkdir(parents=True, exist_ok=True)
    if preprocess_on:
        res = preprocess_document(
            file_path,
            output_dir=work_dir,
            max_side=max_side,
            include_ocr_variant=False,
        )
        return res.page_paths

    # Preprocessing OFF: preserve original pixels without deskew or downscale (unless max_side explicitly passed)
    suffix = file_path.suffix.lower()
    if suffix == ".pdf":
        from pdf2image import convert_from_path

        pages = convert_from_path(str(file_path), dpi=200)
        out_paths: list[Path] = []
        for idx, page in enumerate(pages[:3], start=1):
            p = work_dir / f"raw_page_{idx:03d}.jpg"
            page.convert("RGB").save(p, format="JPEG", quality=DEFAULT_JPEG_QUALITY)
            out_paths.append(p)
        return out_paths

    with Image.open(file_path) as raw_img:
        fixed = fix_exif_orientation(raw_img)
        if max_side > 0 and max(fixed.size) > max_side and max_side != 999999:
            ratio = max_side / float(max(fixed.size))
            new_size = (max(1, int(round(fixed.width * ratio))), max(1, int(round(fixed.height * ratio))))
            fixed = fixed.resize(new_size, Image.Resampling.LANCZOS)
        p = work_dir / "raw_page_001.jpg"
        fixed.save(p, format="JPEG", quality=DEFAULT_JPEG_QUALITY)
        return [p]


def build_overlapping_tiles(image_path: Path, tile_dir: Path, count: int = 3) -> list[Path]:
    """Split a tall/dense image into vertical overlapping tiles (<= max 3 images)."""
    tile_dir.mkdir(parents=True, exist_ok=True)
    with Image.open(image_path) as img:
        w, h = img.size
        tiles = min(max(2, count), 3)
        step = h / tiles
        overlap = int(h * 0.10)
        out: list[Path] = []
        for i in range(tiles):
            y0 = max(0, int(round(i * step)) - (overlap if i > 0 else 0))
            y1 = min(h, int(round((i + 1) * step)) + (overlap if i < tiles - 1 else 0))
            crop = img.crop((0, y0, w, y1)).convert("RGB")
            tp = tile_dir / f"tile_{i + 1}.jpg"
            crop.save(tp, format="JPEG", quality=90)
            out.append(tp)
        return out


def estimate_experiment_budget(
    samples: list[SampleSpec],
    experiments: list[str],
    *,
    smoke_models_count: int = 0,
    alt_vision_models_count: int = 0,
    include_baseline: bool = True,
) -> dict[str, Any]:
    """Compute exact API call counts and estimated token usage before running stages."""
    n = len(samples)
    dense_n = sum(
        1 for s in samples if s.expected_doc_type in (DocType.BANK_STATEMENT, DocType.EXPENSE_LIST, DocType.RECEIPT)
    )
    calls_by_stage: dict[str, int] = {}
    vision_calls = 0
    text_calls = 0

    if include_baseline:
        calls_by_stage["BASELINE"] = n * 2
        vision_calls += n * 2

    for exp in experiments:
        key = exp.upper()
        if key == "E1":
            calls_by_stage[key] = n * 2
            vision_calls += n * 2
        elif key == "E2":
            calls_by_stage[key] = n * 2 * 3
            vision_calls += n * 2 * 3
        elif key == "E3":
            calls_by_stage[key] = dense_n * 3
            vision_calls += dense_n * 3
        elif key == "E4":
            calls_by_stage[key] = n * 2 * 2
            vision_calls += n * 2 * 2
        elif key == "E5":
            calls_by_stage[key] = n * 2  # n VLM+OCR + n text-only-OCR
            vision_calls += n
            text_calls += n
        elif key == "E6":
            calls_by_stage[key] = n  # worst-case combined fallback
            vision_calls += n
        elif key == "E7":
            calls_by_stage[key] = n * 4
            vision_calls += n * 4
        elif key == "E8":
            calls = (n * 2 * max(0, alt_vision_models_count)) + smoke_models_count
            calls_by_stage[key] = calls
            vision_calls += calls
        elif key == "E9":
            calls_by_stage[key] = 0

    total_calls = sum(calls_by_stage.values())
    # Vision tokens on Groq qwen3.8: ~2048 per image + ~300 prompt tokens = ~2350 input, ~200 output avg
    # Text-only tokens: ~900 input, ~300 output avg
    est_tokens_in = (vision_calls * 2350) + (text_calls * 900)
    est_tokens_out = (vision_calls * 200) + (text_calls * 300)
    return {
        "calls_by_stage": calls_by_stage,
        "TOTAL_ESTIMATED_CALLS": total_calls,
        "ESTIMATED_VISION_CALLS": vision_calls,
        "ESTIMATED_TEXT_CALLS": text_calls,
        "ESTIMATED_TOKENS_IN": est_tokens_in,
        "ESTIMATED_TOKENS_OUT": est_tokens_out,
        "ESTIMATED_TOTAL_TOKENS": est_tokens_in + est_tokens_out,
    }


def _score_call_metrics(
    sample: SampleSpec,
    pred_doc_type: DocType,
    pred_fields: dict[str, Any] | None,
) -> tuple[bool, float, int]:
    cls_ok = pred_doc_type == sample.expected_doc_type
    comps = compare_fields_to_ground_truth(sample.ground_truth_fields, pred_fields)
    scorable = [c for c in comps if not c.get("known_schema_gap")]
    field_acc = (
        sum(1 for c in scorable if c["correct"]) / len(scorable) if scorable else 1.0
    )
    return cls_ok, field_acc, len(scorable)


def _merge_dict_list_outputs(dicts: list[dict[str, Any]], doc_type: DocType) -> dict[str, Any]:
    if not dicts:
        return {}
    if len(dicts) == 1:
        return dicts[0]
    merged = dict(dicts[0])
    if doc_type in (DocType.BANK_STATEMENT, DocType.EXPENSE_LIST):
        seen_rows: set[str] = set()
        rows: list[dict[str, Any]] = []
        for d in dicts:
            for r in d.get("rows") or []:
                sig = json.dumps(r, sort_keys=True, default=str)
                if sig not in seen_rows:
                    seen_rows.add(sig)
                    rows.append(r)
        merged["rows"] = rows
    elif doc_type in (DocType.INVOICE, DocType.RECEIPT):
        seen_items: set[str] = set()
        items: list[dict[str, Any]] = []
        for d in dicts:
            for it in d.get("line_items") or []:
                sig = json.dumps(it, sort_keys=True, default=str)
                if sig not in seen_items:
                    seen_items.add(sig)
                    items.append(it)
            for k, v in d.items():
                if k not in ("line_items", "uncertain_fields") and merged.get(k) is None and v is not None:
                    merged[k] = v
        merged["line_items"] = items
    return merged


def run_experiments_suite(
    *,
    samples: list[SampleSpec],
    baseline_records: dict[str, dict[str, Any]],
    runner: DiagnosticLLMRunner,
    vision_model: str,
    text_model: str,
    out_dir: Path,
    selected_experiments: list[str],
    smoke_test_report: dict[str, Any] | None = None,
) -> list[dict[str, Any]]:
    """Run controlled ablation experiments E1..E8 one variable at a time."""
    rows: list[dict[str, Any]] = []
    work_root = out_dir / "_exp_work"
    base_cls_prompt, base_cls_ver = load_prompt("classify_v1")

    def _run_variant_on_sample(
        sample: SampleSpec,
        *,
        exp_id: str,
        setting_name: str,
        preprocess_on: bool = True,
        max_side: int = 1600,
        use_tiles: bool = False,
        prompt_style: str = "baseline",
        ocr_mode: str = "none",  # "none" | "vlm_plus_ocr" | "text_only_ocr"
        cls_mode: str = "vlm",  # "vlm" | "ocr_keywords" | "combined"
        use_json_mode: bool = True,
        max_tokens: int | None = None,
        override_vision_model: str | None = None,
    ) -> dict[str, Any]:
        v_model = override_vision_model or vision_model
        img_dir = work_root / exp_id / setting_name / sample.sample_id
        pages = prepare_images_for_setting(
            file_path=sample.file_path,
            work_dir=img_dir,
            preprocess_on=preprocess_on,
            max_side=max_side,
        )
        sample_sha = hashlib.sha256(sample.file_path.read_bytes()).hexdigest()
        ocr_text = baseline_records.get(sample.sample_id, {}).get("ocr_text", "") or ""

        # Step A: Classification
        cls_call: TracedLLMCall | None = None
        if cls_mode == "ocr_keywords":
            pred_type, _conf, _rsn = ocr_keyword_classify(ocr_text)
        elif cls_mode == "combined":
            kw_type, kw_conf, _ = ocr_keyword_classify(ocr_text)
            if kw_conf >= 0.80 and kw_type != DocType.UNKNOWN:
                pred_type = kw_type
            else:
                cls_call = runner.call_traced(
                    cache_key_id=f"{sample_sha}:{exp_id}:{setting_name}:cls",
                    prompt_text=base_cls_prompt + f"\nOCR hint:\n{scrub_text(ocr_text[:1500])}",
                    prompt_version=f"{base_cls_ver}+ocr_combined",
                    schema=Classification,
                    model_name=v_model,
                    image_paths=pages[:3],
                    use_json_mode=use_json_mode,
                    max_tokens=max_tokens,
                    experiment_tag=f"{exp_id}:{setting_name}",
                )
                pred_type = (
                    cls_call.parsed_model.doc_type
                    if cls_call.parsed_model is not None
                    else DocType.UNKNOWN
                )
        else:
            c_prompt = base_cls_prompt
            c_ver = base_cls_ver
            if prompt_style == "strict":
                c_prompt += STRICT_SUFFIX_INSTRUCTIONS
                c_ver += "_strict"
            elif prompt_style == "few_shot":
                c_prompt += FEW_SHOT_CLASSIFY_EXAMPLES
                c_ver += "_fewshot"

            cls_call = runner.call_traced(
                cache_key_id=f"{sample_sha}:{exp_id}:{setting_name}:cls",
                prompt_text=c_prompt,
                prompt_version=c_ver,
                schema=Classification,
                model_name=v_model,
                image_paths=pages[:3],
                use_json_mode=use_json_mode,
                max_tokens=max_tokens,
                experiment_tag=f"{exp_id}:{setting_name}",
            )
            pred_type = (
                cls_call.parsed_model.doc_type
                if cls_call.parsed_model is not None
                else DocType.UNKNOWN
            )

        # Step B: Extraction (use expected schema if classification succeeded, or fallback to unknown)
        target_type = pred_type if pred_type in _SCHEMA_MAP else DocType.UNKNOWN
        ext_calls: list[TracedLLMCall] = []
        pred_fields: dict[str, Any] = {}

        if target_type != DocType.UNKNOWN:
            pname, schema_cls = _SCHEMA_MAP[target_type]
            ep_text, ep_ver = load_prompt(pname)
            if prompt_style == "strict":
                ep_text += STRICT_SUFFIX_INSTRUCTIONS
                ep_ver += "_strict"
            elif prompt_style == "few_shot":
                ep_text += FEW_SHOT_EXTRACT_BY_TYPE.get(target_type.value, "")
                ep_ver += "_fewshot"

            if ocr_mode == "vlm_plus_ocr":
                ep_text += f"\n\nOCR TEXT CROSS-REFERENCE (verify spellings/numbers):\n{scrub_text(ocr_text[:3000])}\n"
                ep_ver += "+ocr"
            elif ocr_mode == "text_only_ocr":
                ep_text += f"\n\nDOCUMENT OCR TEXT ONLY (no image provided):\n{scrub_text(ocr_text[:4000])}\n"
                ep_ver += "+text_ocr"

            if use_tiles and pages:
                tiles = build_overlapping_tiles(pages[0], img_dir / "tiles", count=3)
                tile_dicts: list[dict[str, Any]] = []
                for idx, tile in enumerate(tiles):
                    ec = runner.call_traced(
                        cache_key_id=f"{sample_sha}:{exp_id}:{setting_name}:tile{idx}",
                        prompt_text=ep_text + f"\n(Image tile {idx + 1} of {len(tiles)})",
                        prompt_version=f"{ep_ver}+tile",
                        schema=schema_cls,
                        model_name=v_model,
                        image_paths=[tile],
                        use_json_mode=use_json_mode,
                        max_tokens=max_tokens,
                        experiment_tag=f"{exp_id}:{setting_name}",
                    )
                    ext_calls.append(ec)
                    if ec.parsed_model is not None:
                        tile_dicts.append(ec.parsed_model.model_dump(mode="json"))
                pred_fields = _merge_dict_list_outputs(tile_dicts, target_type)
            else:
                img_arg = None if ocr_mode == "text_only_ocr" else pages[:3]
                model_for_ext = text_model if ocr_mode == "text_only_ocr" else v_model
                ec = runner.call_traced(
                    cache_key_id=f"{sample_sha}:{exp_id}:{setting_name}:ext",
                    prompt_text=ep_text,
                    prompt_version=ep_ver,
                    schema=schema_cls,
                    model_name=model_for_ext,
                    image_paths=img_arg,
                    use_json_mode=use_json_mode,
                    max_tokens=max_tokens,
                    experiment_tag=f"{exp_id}:{setting_name}",
                )
                ext_calls.append(ec)
                if ec.parsed_model is not None:
                    pred_fields = ec.parsed_model.model_dump(mode="json")

        cls_ok, field_acc, scorable_n = _score_call_metrics(sample, pred_type, pred_fields)
        all_calls = ([cls_call] if cls_call else []) + ext_calls
        schema_failures = sum(1 for c in all_calls if c.schema_errors and c.parsed_model is None)
        api_errors = sum(1 for c in all_calls if c.api_error)
        tokens_in = sum(c.tokens_in for c in all_calls)
        tokens_out = sum(c.tokens_out for c in all_calls)
        reasoning_tokens = sum(c.reasoning_tokens for c in all_calls)
        finish_reasons = [c.finish_reason for c in all_calls if c.finish_reason]
        latency_ms = sum(c.latency_ms for c in all_calls)

        return {
            "experiment": exp_id,
            "setting": setting_name,
            "sample_id": sample.sample_id,
            "expected_doc_type": sample.expected_doc_type.value,
            "predicted_doc_type": pred_type.value,
            "doc_type_correct": cls_ok,
            "field_accuracy": round(field_acc, 4),
            "scorable_fields": scorable_n,
            "schema_failures": schema_failures,
            "api_errors": api_errors,
            "tokens_in": tokens_in,
            "tokens_out": tokens_out,
            "reasoning_tokens": reasoning_tokens,
            "finish_reasons": "|".join(finish_reasons),
            "latency_ms": latency_ms,
        }

    # Include Baseline reference rows directly from Step 1 runs
    for sample in samples:
        base = baseline_records.get(sample.sample_id, {})
        pred_type = DocType(base.get("predicted_doc_type", "unknown"))
        pred_fields = base.get("extracted_fields") or {}
        cls_ok, field_acc, scorable_n = _score_call_metrics(sample, pred_type, pred_fields)
        rows.append(
            {
                "experiment": "BASELINE",
                "setting": "current_pipeline",
                "sample_id": sample.sample_id,
                "expected_doc_type": sample.expected_doc_type.value,
                "predicted_doc_type": pred_type.value,
                "doc_type_correct": cls_ok,
                "field_accuracy": round(field_acc, 4),
                "scorable_fields": scorable_n,
                "schema_failures": int(base.get("schema_failures", 0)),
                "api_errors": int(base.get("api_errors", 0)),
                "tokens_in": int(base.get("tokens_in", 0)),
                "tokens_out": int(base.get("tokens_out", 0)),
                "reasoning_tokens": int(base.get("reasoning_tokens", 0)),
                "finish_reasons": base.get("finish_reasons", ""),
                "latency_ms": int(base.get("latency_ms", 0)),
            }
        )

    for exp in [e.upper() for e in selected_experiments]:
        if exp == "E1":
            for s in samples:
                rows.append(
                    _run_variant_on_sample(
                        s, exp_id="E1", setting_name="preprocess_off", preprocess_on=False, max_side=999999
                    )
                )
        elif exp == "E2":
            for side in (1200, 1600, 2048, 2560):
                for s in samples:
                    if side == 1600:
                        base_row = next(
                            r for r in rows if r["experiment"] == "BASELINE" and r["sample_id"] == s.sample_id
                        )
                        rows.append({**base_row, "experiment": "E2", "setting": "max_side_1600"})
                    else:
                        rows.append(
                            _run_variant_on_sample(
                                s, exp_id="E2", setting_name=f"max_side_{side}", preprocess_on=True, max_side=side
                            )
                        )
        elif exp == "E3":
            dense_samples = [
                s
                for s in samples
                if s.expected_doc_type in (DocType.BANK_STATEMENT, DocType.EXPENSE_LIST, DocType.RECEIPT)
            ]
            for s in dense_samples:
                rows.append(
                    _run_variant_on_sample(s, exp_id="E3", setting_name="overlapping_tiles", use_tiles=True)
                )
        elif exp == "E4":
            for style in ("strict", "few_shot"):
                for s in samples:
                    rows.append(
                        _run_variant_on_sample(s, exp_id="E4", setting_name=f"prompt_{style}", prompt_style=style)
                    )
        elif exp == "E5":
            for mode in ("vlm_plus_ocr", "text_only_ocr"):
                for s in samples:
                    rows.append(
                        _run_variant_on_sample(s, exp_id="E5", setting_name=mode, ocr_mode=mode)
                    )
        elif exp == "E6":
            for cm in ("ocr_keywords", "combined"):
                for s in samples:
                    rows.append(
                        _run_variant_on_sample(s, exp_id="E6", setting_name=f"classify_{cm}", cls_mode=cm)
                    )
        elif exp == "E7":
            for s in samples:
                rows.append(
                    _run_variant_on_sample(
                        s, exp_id="E7", setting_name="json_mode_off", use_json_mode=False
                    )
                )
                rows.append(
                    _run_variant_on_sample(
                        s, exp_id="E7", setting_name="max_tokens_1500", use_json_mode=True, max_tokens=1500
                    )
                )
        elif exp == "E8":
            # Include smoke test models accepting images other than primary vision_model
            if smoke_test_report:
                alt_visions = [
                    m["model_id"]
                    for m in smoke_test_report.get("models", [])
                    if m.get("accepts_images") and m.get("model_id") != vision_model
                ]
                for mid in alt_visions:
                    for s in samples:
                        rows.append(
                            _run_variant_on_sample(
                                s, exp_id="E8", setting_name=f"model_{mid}", override_vision_model=mid
                            )
                        )

    return rows
