from __future__ import annotations

import re
from collections import defaultdict
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from decimal import Decimal
from typing import Any

from app.validators.types import parse_date_value, to_decimal

AMOUNT_FIELDS: frozenset[str] = frozenset(
    {
        "subtotal",
        "cgst",
        "sgst",
        "igst",
        "total_tax",
        "total_amount",
        "amount_in_figures",
        "amount",
        "unit_price",
        "quantity",
        "debit",
        "credit",
        "balance",
    }
)

DATE_FIELDS: frozenset[str] = frozenset(
    {
        "invoice_date",
        "due_date",
        "cheque_date",
        "period_start",
        "period_end",
        "date",
    }
)

IGNORED_SCALAR_FIELDS: frozenset[str] = frozenset(
    {"uncertain_fields", "line_items", "rows"}
)

# Approximate USD per 1M tokens (input, output) for research cost tracking
MODEL_PRICING_PER_1M: dict[str, tuple[Decimal, Decimal]] = {
    "llama-3.3-70b-versatile": (Decimal("0.59"), Decimal("0.79")),
    "llama-3.1-8b-instant": (Decimal("0.05"), Decimal("0.08")),
    "meta-llama/llama-4-scout-17b-16e-instruct": (Decimal("0.11"), Decimal("0.34")),
    "meta-llama/llama-4-maverick-17b-128e-instruct": (Decimal("0.20"), Decimal("0.60")),
    "openai/gpt-oss-120b": (Decimal("0.15"), Decimal("0.60")),
    "openai/gpt-oss-20b": (Decimal("0.075"), Decimal("0.30")),
    "qwen/qwen3.8-27b": (Decimal("0.20"), Decimal("0.60")),
}
DEFAULT_PRICING_PER_1M: tuple[Decimal, Decimal] = (Decimal("0.25"), Decimal("0.50"))
ONE_MILLION = Decimal("1000000")


def estimate_cost_usd(
    model_name: str | None,
    tokens_in: int,
    tokens_out: int,
) -> Decimal:
    """Estimate USD inference cost from token counts (quantized to 5 decimals)."""
    if tokens_in <= 0 and tokens_out <= 0:
        return Decimal("0.00000")
    key = (model_name or "").strip().lower()
    in_rate, out_rate = MODEL_PRICING_PER_1M.get(key, DEFAULT_PRICING_PER_1M)
    cost = (
        (Decimal(tokens_in) * in_rate / ONE_MILLION)
        + (Decimal(tokens_out) * out_rate / ONE_MILLION)
    )
    return cost.quantize(Decimal("0.00001"))


def _normalize_string(value: Any) -> str | None:
    if value is None:
        return None
    text = str(value).strip().lower()
    if not text:
        return None
    text = re.sub(r"[^\w\s/-]", "", text)
    text = re.sub(r"\s+", " ", text).strip()
    return text or None


def normalize_field_value(field_name: str, value: Any) -> Any:
    """Normalize a field value according to its semantic type for exact-match eval."""
    if value is None or value == "":
        return None
    if field_name in AMOUNT_FIELDS:
        dec = to_decimal(value)
        return dec.quantize(Decimal("0.01")) if dec is not None else None
    if field_name in DATE_FIELDS:
        parsed = parse_date_value(value)
        return parsed.isoformat() if parsed is not None else _normalize_string(value)
    return _normalize_string(value)


def fields_match(field_name: str, expected: Any, predicted: Any) -> bool:
    exp_norm = normalize_field_value(field_name, expected)
    pred_norm = normalize_field_value(field_name, predicted)
    if exp_norm is None and pred_norm is None:
        return True
    if exp_norm is None or pred_norm is None:
        return False
    if isinstance(exp_norm, Decimal) and isinstance(pred_norm, Decimal):
        return abs(exp_norm - pred_norm) <= Decimal("0.01")
    return exp_norm == pred_norm


def _canonicalize_journal_lines(
    lines: Sequence[Mapping[str, Any]],
    *,
    code_by_name: Mapping[str, str] | None = None,
) -> dict[tuple[str, str], Decimal]:
    """Convert journal lines into canonical {(account_code, 'D'|'C'): Decimal_amount}."""
    totals: dict[tuple[str, str], Decimal] = defaultdict(lambda: Decimal("0.00"))
    for ln in lines:
        raw_code = ln.get("account_code")
        raw_name = ln.get("account_name")
        code = str(raw_code).strip() if raw_code else ""
        if not code and raw_name and code_by_name:
            code = code_by_name.get(str(raw_name).strip(), str(raw_name).strip())
        if not code and raw_name:
            code = str(raw_name).strip().lower()

        debit = (to_decimal(ln.get("debit")) or Decimal("0.00")).quantize(Decimal("0.01"))
        credit = (to_decimal(ln.get("credit")) or Decimal("0.00")).quantize(Decimal("0.01"))
        if debit > Decimal("0.00"):
            totals[(code, "D")] += debit
        if credit > Decimal("0.00"):
            totals[(code, "C")] += credit
    return dict(totals)


def journal_entries_match(
    gt_lines: Sequence[Mapping[str, Any]],
    pred_lines: Sequence[Mapping[str, Any]],
    *,
    code_by_name: Mapping[str, str] | None = None,
) -> bool:
    """Return True iff predicted lines match ground truth accounts AND Decimal amounts."""
    if not gt_lines or not pred_lines:
        return False
    gt_map = _canonicalize_journal_lines(gt_lines, code_by_name=code_by_name)
    pred_map = _canonicalize_journal_lines(pred_lines, code_by_name=code_by_name)
    if set(gt_map.keys()) != set(pred_map.keys()):
        return False
    return all(abs(gt_map[k] - pred_map[k]) <= Decimal("0.01") for k in gt_map)


@dataclass(frozen=True)
class FieldPRF1:
    field: str
    tp: int
    fp: int
    fn: int
    precision: float
    recall: float
    f1: float


@dataclass(frozen=True)
class ConfusionMatrix:
    labels: list[str]
    matrix: list[list[int]]


@dataclass(frozen=True)
class SampleEvalOutcome:
    sample_id: str
    sample_name: str
    gt_doc_type: str
    pred_doc_type: str
    doc_type_correct: bool
    field_matches: dict[str, bool]
    field_tp: dict[str, int]
    field_fp: dict[str, int]
    field_fn: dict[str, int]
    journal_correct: bool
    decision: str
    zero_corrections: bool
    corrections_needed: int
    tokens_in: int
    tokens_out: int
    cost_usd: Decimal
    latency_ms: int


@dataclass(frozen=True)
class VariantMetricsSummary:
    variant: str
    split: str
    sample_count: int
    doc_type_accuracy: float
    doc_type_macro_f1: float
    field_metrics: dict[str, FieldPRF1]
    field_macro_f1: float
    journal_entry_accuracy: float
    auto_post_rate: float
    auto_post_error_rate: float
    zero_correction_share: float
    mean_tokens_in: float
    mean_tokens_out: float
    mean_tokens_total: float
    mean_cost_usd: Decimal
    mean_latency_ms: float
    confusion_matrix: ConfusionMatrix = field(default_factory=lambda: ConfusionMatrix([], []))


def evaluate_single_sample(
    *,
    sample_id: str,
    sample_name: str,
    ground_truth: Mapping[str, Any],
    predicted: Mapping[str, Any],
    tokens_in: int = 0,
    tokens_out: int = 0,
    cost_usd: Decimal = Decimal("0.00000"),
    latency_ms: int = 0,
    code_by_name: Mapping[str, str] | None = None,
) -> SampleEvalOutcome:
    gt_doc_type = str(ground_truth.get("doc_type") or "unknown")
    pred_doc_type = str(predicted.get("doc_type") or "unknown")
    doc_type_correct = gt_doc_type == pred_doc_type

    gt_fields = dict(ground_truth.get("fields") or {})
    pred_fields = dict(predicted.get("fields") or {})

    all_keys = sorted(
        (set(gt_fields.keys()) | set(pred_fields.keys())) - IGNORED_SCALAR_FIELDS
    )
    field_matches: dict[str, bool] = {}
    field_tp: dict[str, int] = {}
    field_fp: dict[str, int] = {}
    field_fn: dict[str, int] = {}
    field_errors = 0

    for key in all_keys:
        gt_val = gt_fields.get(key)
        pred_val = pred_fields.get(key)
        if isinstance(gt_val, (dict, list)) or isinstance(pred_val, (dict, list)):
            continue
        gt_norm = normalize_field_value(key, gt_val)
        pred_norm = normalize_field_value(key, pred_val)

        if gt_norm is None and pred_norm is None:
            continue
        matched = fields_match(key, gt_val, pred_val)
        field_matches[key] = matched
        if not matched:
            field_errors += 1

        if gt_norm is not None and pred_norm is not None:
            if matched:
                field_tp[key] = 1
            else:
                field_fp[key] = 1
                field_fn[key] = 1
        elif gt_norm is not None and pred_norm is None:
            field_fn[key] = 1
        elif gt_norm is None and pred_norm is not None:
            field_fp[key] = 1

    gt_lines = list(ground_truth.get("journal_lines") or [])
    pred_lines = list(predicted.get("journal_lines") or [])
    j_ok = journal_entries_match(gt_lines, pred_lines, code_by_name=code_by_name)
    decision = str(predicted.get("decision") or "needs_review")

    corrections_needed = field_errors + (0 if j_ok else 1)
    zero_corrections = (field_errors == 0) and j_ok

    return SampleEvalOutcome(
        sample_id=sample_id,
        sample_name=sample_name,
        gt_doc_type=gt_doc_type,
        pred_doc_type=pred_doc_type,
        doc_type_correct=doc_type_correct,
        field_matches=field_matches,
        field_tp=field_tp,
        field_fp=field_fp,
        field_fn=field_fn,
        journal_correct=j_ok,
        decision=decision,
        zero_corrections=zero_corrections,
        corrections_needed=corrections_needed,
        tokens_in=tokens_in,
        tokens_out=tokens_out,
        cost_usd=cost_usd,
        latency_ms=latency_ms,
    )


def build_confusion_matrix(
    y_true: Sequence[str],
    y_pred: Sequence[str],
    *,
    labels: Sequence[str] | None = None,
) -> ConfusionMatrix:
    ordered_labels = (
        list(labels)
        if labels is not None
        else sorted(set(y_true) | set(y_pred))
    )
    index_by_label = {lbl: idx for idx, lbl in enumerate(ordered_labels)}
    size = len(ordered_labels)
    matrix = [[0] * size for _ in range(size)]
    for t, p in zip(y_true, y_pred):
        if t in index_by_label and p in index_by_label:
            matrix[index_by_label[t]][index_by_label[p]] += 1
    return ConfusionMatrix(labels=ordered_labels, matrix=matrix)


def _macro_f1_from_cm(cm: ConfusionMatrix) -> float:
    if not cm.labels:
        return 0.0
    f1s: list[float] = []
    n = len(cm.labels)
    for idx in range(n):
        tp = cm.matrix[idx][idx]
        fp = sum(cm.matrix[r][idx] for r in range(n) if r != idx)
        fn = sum(cm.matrix[idx][c] for c in range(n) if c != idx)
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        f1s.append(f1)
    return sum(f1s) / len(f1s)


def compute_variant_metrics(
    variant: str,
    split: str,
    outcomes: Sequence[SampleEvalOutcome],
) -> VariantMetricsSummary:
    n = len(outcomes)
    if n == 0:
        return VariantMetricsSummary(
            variant=variant,
            split=split,
            sample_count=0,
            doc_type_accuracy=0.0,
            doc_type_macro_f1=0.0,
            field_metrics={},
            field_macro_f1=0.0,
            journal_entry_accuracy=0.0,
            auto_post_rate=0.0,
            auto_post_error_rate=0.0,
            zero_correction_share=0.0,
            mean_tokens_in=0.0,
            mean_tokens_out=0.0,
            mean_tokens_total=0.0,
            mean_cost_usd=Decimal("0.00000"),
            mean_latency_ms=0.0,
        )

    y_true = [o.gt_doc_type for o in outcomes]
    y_pred = [o.pred_doc_type for o in outcomes]
    cm = build_confusion_matrix(y_true, y_pred)
    doc_type_accuracy = sum(1 for o in outcomes if o.doc_type_correct) / n
    doc_type_macro_f1 = _macro_f1_from_cm(cm)

    tp_totals: dict[str, int] = defaultdict(int)
    fp_totals: dict[str, int] = defaultdict(int)
    fn_totals: dict[str, int] = defaultdict(int)
    all_fields: set[str] = set()
    for o in outcomes:
        all_fields.update(o.field_tp.keys())
        all_fields.update(o.field_fp.keys())
        all_fields.update(o.field_fn.keys())
        for k, v in o.field_tp.items():
            tp_totals[k] += v
        for k, v in o.field_fp.items():
            fp_totals[k] += v
        for k, v in o.field_fn.items():
            fn_totals[k] += v

    field_metrics: dict[str, FieldPRF1] = {}
    for k in sorted(all_fields):
        tp, fp, fn = tp_totals[k], fp_totals[k], fn_totals[k]
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn) if (tp + fn) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        field_metrics[k] = FieldPRF1(
            field=k, tp=tp, fp=fp, fn=fn, precision=prec, recall=rec, f1=f1
        )

    field_macro_f1 = (
        sum(fm.f1 for fm in field_metrics.values()) / len(field_metrics)
        if field_metrics
        else 0.0
    )

    journal_entry_accuracy = sum(1 for o in outcomes if o.journal_correct) / n

    auto_posted = [o for o in outcomes if o.decision == "auto_post"]
    auto_post_rate = len(auto_posted) / n
    auto_post_errors = sum(
        1 for o in auto_posted if (not o.journal_correct or not o.doc_type_correct)
    )
    auto_post_error_rate = (auto_post_errors / len(auto_posted)) if auto_posted else 0.0

    zero_correction_share = sum(1 for o in outcomes if o.zero_corrections) / n

    total_in = sum(o.tokens_in for o in outcomes)
    total_out = sum(o.tokens_out for o in outcomes)
    total_cost = sum((o.cost_usd for o in outcomes), Decimal("0.00000"))
    total_lat = sum(o.latency_ms for o in outcomes)

    return VariantMetricsSummary(
        variant=variant,
        split=split,
        sample_count=n,
        doc_type_accuracy=doc_type_accuracy,
        doc_type_macro_f1=doc_type_macro_f1,
        field_metrics=field_metrics,
        field_macro_f1=field_macro_f1,
        journal_entry_accuracy=journal_entry_accuracy,
        auto_post_rate=auto_post_rate,
        auto_post_error_rate=auto_post_error_rate,
        zero_correction_share=zero_correction_share,
        mean_tokens_in=total_in / n,
        mean_tokens_out=total_out / n,
        mean_tokens_total=(total_in + total_out) / n,
        mean_cost_usd=(total_cost / Decimal(n)).quantize(Decimal("0.00001")),
        mean_latency_ms=total_lat / n,
        confusion_matrix=cm,
    )
