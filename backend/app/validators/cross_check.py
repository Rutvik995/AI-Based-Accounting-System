from __future__ import annotations

import re
import uuid
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from typing import Any

from rapidfuzz import fuzz
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.models.entities import Document, Extraction, Transaction
from app.models.enums import TxnStatus
from app.validators.types import ValidationResult, make_result, parse_date_value, to_decimal

_NUMBER_TOKEN_RE = re.compile(r"\d[\d,]*\.?\d*")


def _extract_field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def _date_candidates(d: date) -> list[str]:
    return [
        d.strftime("%Y-%m-%d"),
        d.strftime("%d/%m/%Y"),
        d.strftime("%d-%m-%Y"),
        d.strftime("%d.%m.%Y"),
        f"{d.day}/{d.month}/{d.year}",
        f"{d.day:02d}/{d.month:02d}/{d.strftime('%y')}",
        d.strftime("%d %b %Y"),
        d.strftime("%d %B %Y"),
    ]


def _amount_matches_ocr(amount: Decimal, ocr_text: str, threshold: int) -> bool:
    """Check if a monetary Decimal matches a numeric token or fuzzy string in OCR text."""
    # Exact numeric comparison against parsed numbers in OCR text (handles Indian commas)
    for raw_tok in _NUMBER_TOKEN_RE.findall(ocr_text):
        cleaned = raw_tok.replace(",", "")
        try:
            ocr_num = Decimal(cleaned)
        except Exception:
            continue
        if abs(ocr_num - amount) <= Decimal("0.01"):
            return True

    norm_ocr = ocr_text.replace(",", "")
    for variant in {f"{amount:.2f}", str(amount.normalize())}:
        if variant in norm_ocr or fuzz.partial_ratio(variant, norm_ocr) >= max(threshold, 90):
            return True
    return False


def _date_matches_ocr(dt: date, ocr_text: str, threshold: int) -> bool:
    lower_ocr = ocr_text.lower()
    for candidate in _date_candidates(dt):
        low = candidate.lower()
        if low in lower_ocr or fuzz.partial_ratio(low, lower_ocr) >= threshold:
            return True
    return False


def _string_matches_ocr(value: str, ocr_text: str, threshold: int) -> bool:
    target = value.strip().upper()
    if not target:
        return True
    ocr_up = ocr_text.upper()
    if target in ocr_up:
        return True
    return fuzz.partial_ratio(target, ocr_up) >= threshold


def evaluate_ocr_agreement(
    fields: Mapping[str, Any] | Any,
    ocr_text: str | None,
    *,
    threshold: int = 85,
) -> tuple[ValidationResult, float]:
    """Cross-check total_amount, invoice_date, and invoice_number against OCR text."""
    if not ocr_text or not ocr_text.strip():
        return (
            make_result("ocr_agreement", False, "OCR text is empty; cannot cross-check fields"),
            0.0,
        )

    amount_val = to_decimal(
        _extract_field(fields, "total_amount") or _extract_field(fields, "amount_in_figures")
    )
    date_val = parse_date_value(
        _extract_field(fields, "invoice_date") or _extract_field(fields, "cheque_date")
    )
    inv_num = _extract_field(fields, "invoice_number") or _extract_field(fields, "cheque_number")

    checked: list[str] = []
    disagreed: list[str] = []

    if amount_val is not None:
        checked.append("total_amount")
        if not _amount_matches_ocr(amount_val, ocr_text, threshold):
            disagreed.append("total_amount")

    if date_val is not None:
        checked.append("invoice_date")
        if not _date_matches_ocr(date_val, ocr_text, threshold):
            disagreed.append("invoice_date")

    if inv_num is not None and str(inv_num).strip():
        checked.append("invoice_number")
        if not _string_matches_ocr(str(inv_num), ocr_text, threshold):
            disagreed.append("invoice_number")

    if not checked:
        return (
            make_result(
                "ocr_agreement",
                False,
                "No verifiable fields (total_amount, invoice_date, invoice_number) extracted",
            ),
            0.0,
        )

    score = (len(checked) - len(disagreed)) / float(len(checked))
    if disagreed:
        return (
            make_result(
                "ocr_agreement",
                False,
                f"OCR disagreement on: {', '.join(disagreed)} (checked: {', '.join(checked)})",
            ),
            score,
        )

    return (
        make_result(
            "ocr_agreement",
            True,
            f"All checked fields match OCR text: {', '.join(checked)}",
        ),
        1.0,
    )


def validate_ocr_agreement(
    fields: Mapping[str, Any] | Any,
    ocr_text: str | None,
    *,
    threshold: int = 85,
) -> ValidationResult:
    result, _ = evaluate_ocr_agreement(fields, ocr_text, threshold=threshold)
    return result


def validate_duplicate(
    db: Session,
    org_id: uuid.UUID,
    *,
    counterparty: str | None = None,
    description: str | None = None,
    amount: Any = None,
    txn_date: Any = None,
    invoice_number: str | None = None,
    exclude_transaction_id: uuid.UUID | None = None,
) -> ValidationResult:
    """Check if an already-posted transaction in the same org matches this bill/payment."""
    dec_amount = to_decimal(amount)
    parsed_date = parse_date_value(txn_date)
    clean_cp = counterparty.strip() if counterparty else None
    clean_desc = description.strip() if description else None
    clean_inv = invoice_number.strip() if invoice_number else None

    base_filter = [
        Transaction.org_id == org_id,
        Transaction.status == TxnStatus.POSTED,
    ]
    if exclude_transaction_id is not None:
        base_filter.append(Transaction.id != exclude_transaction_id)

    if clean_cp and dec_amount is not None and parsed_date is not None:
        dup_txn = db.scalar(
            select(Transaction).where(
                *base_filter,
                func.lower(Transaction.counterparty) == clean_cp.lower(),
                Transaction.amount == dec_amount,
                Transaction.txn_date == parsed_date,
            )
        )
        if dup_txn is not None:
            return make_result(
                "duplicate",
                False,
                f"Duplicate posted transaction {dup_txn.id} for counterparty={clean_cp!r}, "
                f"amount={dec_amount}, date={parsed_date.isoformat()}",
            )

    if clean_desc and dec_amount is not None and parsed_date is not None:
        dup_desc = db.scalar(
            select(Transaction).where(
                *base_filter,
                func.lower(Transaction.description) == clean_desc.lower(),
                Transaction.amount == dec_amount,
                Transaction.txn_date == parsed_date,
            )
        )
        if dup_desc is not None:
            return make_result(
                "duplicate",
                False,
                f"Duplicate posted transaction {dup_desc.id} for description={clean_desc!r}, "
                f"amount={dec_amount}, date={parsed_date.isoformat()}",
            )

    if clean_inv:
        dup_inv = db.scalar(
            select(Transaction)
            .join(Document, Transaction.document_id == Document.id)
            .join(Extraction, Extraction.document_id == Document.id)
            .where(
                *base_filter,
                Document.org_id == org_id,
                func.lower(Extraction.fields["invoice_number"].astext) == clean_inv.lower(),
            )
        )
        if dup_inv is not None:
            return make_result(
                "duplicate",
                False,
                f"Duplicate posted transaction {dup_inv.id} with invoice_number={clean_inv!r}",
            )

    return make_result("duplicate", True, "No duplicate posted transaction found")
