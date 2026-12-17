from __future__ import annotations

import re
from dataclasses import dataclass
from decimal import Decimal, InvalidOperation
from typing import Any

from app.core.scrubber import scrub_data
from app.validators.types import parse_date_value

FAILURE_TAXONOMY: dict[str, str] = {
    "A": "INPUT",
    "B": "PREPROCESSING",
    "C": "CLASSIFICATION",
    "D": "READING",
    "E": "LAYOUT/STRUCTURE",
    "F": "SCHEMA/PARSING",
    "G": "HALLUCINATION",
    "H": "LIMITS",
    "I": "MAPPING",
    "J": "VALIDATOR/GATE",
    "K": "INFRA/CONFIG",
}

MONEY_FIELDS = {
    "amount_in_figures",
    "subtotal",
    "cgst",
    "sgst",
    "igst",
    "total_tax",
    "total_amount",
}
DATE_FIELDS = {"cheque_date", "invoice_date", "due_date", "period_start", "period_end"}
KNOWN_SCHEMA_GAPS = {"payment_status"}

_WS_RE = re.compile(r"\s+")
_NON_ALNUM_RE = re.compile(r"[^a-z0-9\s]")


def _norm_str(val: Any) -> str:
    if val is None:
        return ""
    s = str(val).strip().lower()
    s = _NON_ALNUM_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


def _parse_money(val: Any) -> Decimal | None:
    if val is None or val == "":
        return None
    if isinstance(val, bool):
        return None
    try:
        cleaned = str(val).replace(",", "").replace("₹", "").replace("INR", "").strip()
        return Decimal(cleaned).quantize(Decimal("0.01"))
    except (InvalidOperation, ValueError):
        return None


def values_match(field: str, expected: Any, predicted: Any) -> bool:
    """Compare expected vs predicted value using type-aware normalization."""
    if expected is None and predicted is None:
        return True
    if expected is None or predicted is None:
        return False

    if field in MONEY_FIELDS:
        exp_dec = _parse_money(expected)
        pred_dec = _parse_money(predicted)
        if exp_dec is None or pred_dec is None:
            return False
        return abs(exp_dec - pred_dec) <= Decimal("0.01")

    if field in DATE_FIELDS:
        exp_dt = parse_date_value(expected)
        pred_dt = parse_date_value(predicted)
        return exp_dt is not None and exp_dt == pred_dt

    if field in {"ifsc", "cheque_number", "invoice_number", "vendor_gstin", "buyer_gstin"}:
        return re.sub(r"[^A-Z0-9]", "", str(expected).upper()) == re.sub(
            r"[^A-Z0-9]", "", str(predicted).upper()
        )

    if field == "row_count":
        try:
            return int(expected) == int(predicted)
        except (TypeError, ValueError):
            return False

    return _norm_str(expected) == _norm_str(predicted)


def compare_fields_to_ground_truth(
    gt_fields: dict[str, Any],
    pred_fields: dict[str, Any] | None,
) -> list[dict[str, Any]]:
    """Compare each expected ground-truth field against predicted fields (scrubbed)."""
    pred = pred_fields or {}
    comparisons: list[dict[str, Any]] = []

    for field, expected in gt_fields.items():
        if field == "line_items" and isinstance(expected, list):
            pred_items = pred.get("line_items") if isinstance(pred.get("line_items"), list) else []
            item_ok = len(pred_items) == len(expected) and all(
                values_match("description", e.get("description"), p.get("description"))
                and values_match("total_amount", e.get("amount"), p.get("amount"))
                for e, p in zip(expected, pred_items)
                if isinstance(e, dict) and isinstance(p, dict)
            )
            comparisons.append(
                scrub_data(
                    {
                        "field": "line_items",
                        "expected": expected,
                        "predicted": pred_items,
                        "correct": item_ok,
                        "known_schema_gap": False,
                    }
                )
            )
            continue

        if field == "rows" and isinstance(expected, list):
            pred_rows = pred.get("rows") if isinstance(pred.get("rows"), list) else []
            # Check that every sample row in ground truth appears cleanly in predicted rows
            rows_ok = True
            for e_row in expected:
                if not isinstance(e_row, dict):
                    continue
                found = any(
                    isinstance(p_row, dict)
                    and values_match("invoice_date", e_row.get("date"), p_row.get("date"))
                    and values_match("description", e_row.get("description"), p_row.get("description"))
                    and (
                        values_match("total_amount", e_row.get("amount"), p_row.get("amount"))
                        or (
                            values_match("total_amount", e_row.get("debit"), p_row.get("debit"))
                            and values_match("total_amount", e_row.get("credit"), p_row.get("credit"))
                        )
                    )
                    for p_row in pred_rows
                )
                if not found:
                    rows_ok = False
                    break
            comparisons.append(
                scrub_data(
                    {
                        "field": "rows",
                        "expected": expected,
                        "predicted": pred_rows[: len(expected) + 3],
                        "correct": rows_ok and bool(pred_rows),
                        "known_schema_gap": False,
                    }
                )
            )
            continue

        if field == "row_count":
            pred_rows = pred.get("rows") if isinstance(pred.get("rows"), list) else []
            pred_val = len(pred_rows) if pred else None
            comparisons.append(
                scrub_data(
                    {
                        "field": "row_count",
                        "expected": expected,
                        "predicted": pred_val,
                        "correct": values_match("row_count", expected, pred_val),
                        "known_schema_gap": False,
                    }
                )
            )
            continue

        pred_val = pred.get(field)
        comparisons.append(
            scrub_data(
                {
                    "field": field,
                    "expected": expected,
                    "predicted": pred_val,
                    "correct": values_match(field, expected, pred_val),
                    "known_schema_gap": field in KNOWN_SCHEMA_GAPS and field not in pred,
                }
            )
        )

    return comparisons


@dataclass(frozen=True)
class FailureAssignment:
    code: str
    name: str
    evidence: str
    is_infra: bool = False


def is_infra_error(error_text: str | None) -> bool:
    if not error_text:
        return False
    low = error_text.lower()
    patterns = (
        "404",
        "model_not_found",
        "401",
        "unauthorized",
        "invalid_api_key",
        "429",
        "rate_limit",
        "rate limit",
        "timeout",
        "timed out",
        "connection error",
        "connectionerror",
        "exhausted rate-limit retries",
        "finish_reason=length",
        "max_tokens",
    )
    return any(p in low for p in patterns)


def classify_failure_stage(
    *,
    expected_doc_type: str,
    predicted_doc_type: str,
    errors: list[str],
    schema_errors: list[str],
    ocr_text: str,
    field_comparisons: list[dict[str, Any]],
    validation_results: list[dict[str, Any]],
    raw_llm_responses: list[str] | None = None,
    finish_reasons: list[str | None] | None = None,
    no_preprocess_matched_better: bool | None = None,
    image_width: int = 0,
    image_height: int = 0,
) -> FailureAssignment | None:
    """Assign exactly one primary failure stage (A..K) with supporting evidence."""
    joined_errors = " | ".join(errors or [])
    if is_infra_error(joined_errors):
        return FailureAssignment(
            code="K",
            name=FAILURE_TAXONOMY["K"],
            evidence=f"Infra/API failure recorded: {joined_errors[:220]}",
            is_infra=True,
        )

    # H: token/payload limits or truncated JSON (explicitly check finish_reason='length')
    if any(str(fr or "").lower() == "length" for fr in (finish_reasons or [])):
        return FailureAssignment(
            code="H",
            name=FAILURE_TAXONOMY["H"],
            evidence="Model output truncated due to token limit (finish_reason='length').",
        )
    for raw in raw_llm_responses or []:
        stripped = raw.strip()
        if stripped and stripped.startswith("{") and not stripped.endswith("}"):
            return FailureAssignment(
                code="H",
                name=FAILURE_TAXONOMY["H"],
                evidence="Raw LLM output looks truncated (incomplete JSON object).",
            )
    if "413" in joined_errors or "payload too large" in joined_errors.lower():
        return FailureAssignment(
            code="H",
            name=FAILURE_TAXONOMY["H"],
            evidence=f"Payload/image size limit hit: {joined_errors[:200]}",
        )

    # F: schema / JSON parsing failure
    if schema_errors:
        return FailureAssignment(
            code="F",
            name=FAILURE_TAXONOMY["F"],
            evidence=f"Schema/JSON validation error: {schema_errors[0][:200]}",
        )

    # B: preprocessing regression proven by raw-image comparison
    if no_preprocess_matched_better:
        return FailureAssignment(
            code="B",
            name=FAILURE_TAXONOMY["B"],
            evidence="Disabling preprocessing improved accuracy on this sample.",
        )

    # C: wrong classification (excluding infra errors caught above)
    if expected_doc_type != predicted_doc_type:
        return FailureAssignment(
            code="C",
            name=FAILURE_TAXONOMY["C"],
            evidence=(
                f"Classifier predicted {predicted_doc_type!r} instead of {expected_doc_type!r}."
            ),
        )

    # Check failed non-gap fields
    failed_fields = [
        fc for fc in field_comparisons if not fc["correct"] and not fc.get("known_schema_gap")
    ]
    if not failed_fields:
        # Check if validators caused a false failure when fields actually matched ground truth
        failed_val = [v for v in validation_results if not v.get("passed")]
        if failed_val:
            return FailureAssignment(
                code="J",
                name=FAILURE_TAXONOMY["J"],
                evidence=(
                    f"Extracted fields matched ground truth, but validator {failed_val[0]['check']!r} failed: "
                    f"{failed_val[0].get('detail', '')[:140]}"
                ),
            )
        return None

    # A: very low resolution or empty OCR + largely empty extraction
    non_null_preds = sum(1 for fc in field_comparisons if fc.get("predicted") not in (None, "", []))
    if (0 < max(image_width, image_height) < 350 or not ocr_text.strip()) and non_null_preds == 0:
        return FailureAssignment(
            code="A",
            name=FAILURE_TAXONOMY["A"],
            evidence=(
                f"Input degraded/unreadable (dims={image_width}x{image_height}, "
                f"ocr_chars={len(ocr_text.strip())}) and model extracted 0 fields."
            ),
        )

    # E: table/list row count or line_items structural mismatch while scalar fields exist
    failed_names = {fc["field"] for fc in failed_fields}
    if failed_names & {"rows", "row_count", "line_items"}:
        return FailureAssignment(
            code="E",
            name=FAILURE_TAXONOMY["E"],
            evidence=f"Structural/table extraction mismatch on {', '.join(sorted(failed_names & {'rows', 'row_count', 'line_items'}))}.",
        )

    # Check whether expected strings appear in OCR text or predicted value wasn't in OCR/image (G vs D vs E)
    ocr_norm = _norm_str(ocr_text)
    pred_texts = [_norm_str(fc["predicted"]) for fc in failed_fields if fc.get("predicted") is not None]
    exp_in_ocr = any(
        _norm_str(fc["expected"]) and _norm_str(fc["expected"]) in ocr_norm for fc in failed_fields
    )
    exp_in_other_pred = False
    pred_vals_norm = {
        _norm_str(v)
        for v in [c.get("predicted") for c in field_comparisons]
        if v not in (None, "", [])
    }
    for fc in failed_fields:
        en = _norm_str(fc["expected"])
        if en and en in pred_vals_norm:
            exp_in_other_pred = True
            break

    if exp_in_other_pred:
        return FailureAssignment(
            code="E",
            name=FAILURE_TAXONOMY["E"],
            evidence="Expected value appeared in another field (field swap / layout confusion).",
        )

    # Hallucination check: model predicted a concrete value when OCR has neither expected nor predicted string
    has_non_null_wrong = any(fc.get("predicted") not in (None, "", []) for fc in failed_fields)
    if has_non_null_wrong and not exp_in_ocr and ocr_text.strip():
        pred_in_ocr = any(p and p in ocr_norm for p in pred_texts)
        if not pred_in_ocr:
            first = failed_fields[0]
            return FailureAssignment(
                code="G",
                name=FAILURE_TAXONOMY["G"],
                evidence=(
                    f"Model output {first['field']}={first['predicted']!r} not observed in OCR text "
                    f"(expected {first['expected']!r})."
                ),
            )

    # Default character/digit misread (D)
    first = failed_fields[0]
    if exp_in_ocr:
        return FailureAssignment(
            code="D",
            name=FAILURE_TAXONOMY["D"],
            evidence=(
                f"RapidOCR read expected value for {first['field']}, but VLM returned {first['predicted']!r}."
            ),
        )
    return FailureAssignment(
        code="D",
        name=FAILURE_TAXONOMY["D"],
        evidence=(
            f"Character/digit misread on {first['field']}: expected {first['expected']!r}, "
            f"predicted {first['predicted']!r}."
        ),
    )
