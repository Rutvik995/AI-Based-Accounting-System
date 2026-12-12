from __future__ import annotations

import re
import time
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.models.entities import Account
from app.models.enums import DocType, TxnDirection
from app.services.ledger import default_entry
from app.services.ocr import OCRProvider, RapidOCRProvider
from app.validators.types import parse_date_value, to_decimal

_GSTIN_RE = re.compile(r"\b([0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z])\b")
_INV_NO_RE = re.compile(
    r"(?:tax\s+invoice\s+no|invoice\s*(?:no|num|number|#)|inv\s*(?:no|#))\s*[:#-]?\s*([A-Z0-9][A-Z0-9/_-]{2,})",
    re.IGNORECASE,
)
_DATE_RE = re.compile(r"\b(\d{4}-\d{2}-\d{2}|\d{2}[/.-]\d{2}[/.-]\d{4})\b")
_TOTAL_RE = re.compile(
    r"(?:grand\s*total|total\s*amount|net\s*payable|total)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_SUBTOTAL_RE = re.compile(
    r"(?:sub\s*total|taxable\s*value)\s*[:\-]?\s*(?:rs\.?|inr|₹)?\s*([\d,]+(?:\.\d{1,2})?)",
    re.IGNORECASE,
)
_CGST_RE = re.compile(r"cgst[^0-9]*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_SGST_RE = re.compile(r"sgst[^0-9]*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_IGST_RE = re.compile(r"igst[^0-9]*([\d,]+(?:\.\d{1,2})?)", re.IGNORECASE)
_VENDOR_RE = re.compile(r"(?:vendor|from|supplier)\s*[:\-]\s*(.+)", re.IGNORECASE)

_KEYWORD_CATEGORY: tuple[tuple[tuple[str, ...], str, TxnDirection], ...] = (
    (("paper", "toner", "stationery", "office", "pen"), "Office Supplies", TxnDirection.SENT),
    (("rent", "lease", "landlord"), "Rent", TxnDirection.SENT),
    (("electricity", "power", "water", "internet", "broadband", "utility"), "Utilities", TxnDirection.SENT),
    (("flight", "train", "uber", "cab", "hotel", "travel"), "Travel", TxnDirection.SENT),
    (("salary", "payroll", "wages"), "Salaries", TxnDirection.SENT),
    (("consulting", "legal", "audit", "professional"), "Professional Fees", TxnDirection.SENT),
    (("bank charge", "neft fee", "imps fee"), "Bank Charges", TxnDirection.SENT),
    (("sales", "client", "consulting fee", "service revenue"), "Sales", TxnDirection.RECEIVED),
)


def _classify_by_rules(ocr_text: str) -> DocType:
    low = ocr_text.lower()
    if not low.strip():
        return DocType.UNKNOWN
    if "cheque" in low or "ifsc" in low or "a/c payee" in low:
        return DocType.CHEQUE
    if "bank statement" in low or ("opening balance" in low and "closing balance" in low):
        return DocType.BANK_STATEMENT
    if "expense list" in low or "petty cash" in low:
        return DocType.EXPENSE_LIST
    if "tax invoice" in low or "invoice" in low or "gstin" in low:
        return DocType.INVOICE
    if "receipt" in low or "thank you" in low:
        return DocType.RECEIPT
    return DocType.UNKNOWN


def _infer_category_and_direction(ocr_text: str) -> tuple[str, TxnDirection]:
    low = ocr_text.lower()
    for keywords, category, direction in _KEYWORD_CATEGORY:
        if any(kw in low for kw in keywords):
            return category, direction
    return "Miscellaneous Expense", TxnDirection.SENT


def run_classical_baseline(
    page_paths: Sequence[Path],
    accounts: Sequence[Account],
    *,
    ocr_provider: OCRProvider | None = None,
) -> dict[str, Any]:
    """Non-LLM baseline using RapidOCR + regexes + deterministic rules."""
    start = time.perf_counter()
    provider = ocr_provider or RapidOCRProvider()
    ocr_res = provider.extract_pages(page_paths)
    text = ocr_res.full_text
    doc_type = _classify_by_rules(text)

    fields: dict[str, Any] = {}
    gstin_m = _GSTIN_RE.search(text.upper())
    if gstin_m:
        fields["vendor_gstin"] = gstin_m.group(1)

    inv_m = _INV_NO_RE.search(text)
    if inv_m:
        fields["invoice_number"] = inv_m.group(1).strip()

    date_m = _DATE_RE.search(text)
    if date_m:
        parsed_dt = parse_date_value(date_m.group(1))
        if parsed_dt is not None:
            key = "cheque_date" if doc_type == DocType.CHEQUE else "invoice_date"
            fields[key] = parsed_dt.isoformat()

    vendor_m = _VENDOR_RE.search(text)
    if vendor_m:
        fields["vendor_name"] = vendor_m.group(1).strip()
    elif ocr_res.lines:
        for line in ocr_res.lines:
            candidate = line.text.strip()
            if candidate and not any(
                tok in candidate.lower()
                for tok in ("tax invoice", "invoice", "receipt", "date", "total", "gstin")
            ):
                fields["vendor_name"] = candidate
                break

    total_m = _TOTAL_RE.search(text)
    total_amt = to_decimal(total_m.group(1)) if total_m else None
    subtotal_m = _SUBTOTAL_RE.search(text)
    subtotal_amt = to_decimal(subtotal_m.group(1)) if subtotal_m else None
    cgst_m = _CGST_RE.search(text)
    sgst_m = _SGST_RE.search(text)
    igst_m = _IGST_RE.search(text)
    cgst = to_decimal(cgst_m.group(1)) if cgst_m else Decimal("0.00")
    sgst = to_decimal(sgst_m.group(1)) if sgst_m else Decimal("0.00")
    igst = to_decimal(igst_m.group(1)) if igst_m else Decimal("0.00")
    total_tax = cgst + sgst + igst

    if subtotal_amt is not None:
        fields["subtotal"] = f"{subtotal_amt:.2f}"
    if cgst > 0:
        fields["cgst"] = f"{cgst:.2f}"
    if sgst > 0:
        fields["sgst"] = f"{sgst:.2f}"
    if igst > 0:
        fields["igst"] = f"{igst:.2f}"
    if total_tax > 0:
        fields["total_tax"] = f"{total_tax:.2f}"
    if total_amt is not None:
        amt_key = "amount_in_figures" if doc_type == DocType.CHEQUE else "total_amount"
        fields[amt_key] = f"{total_amt:.2f}"

    category, direction = _infer_category_and_direction(text)
    by_name = {acc.name: acc for acc in accounts}
    journal_lines: list[dict[str, Any]] = []

    if total_amt is not None and total_amt > Decimal("0.00"):
        tax_arg = total_tax if total_tax < total_amt else Decimal("0.00")
        tmpl = default_entry(direction, category, total_amt, tax_arg)
        for item in tmpl:
            acc = by_name.get(item.account_name or "")
            journal_lines.append(
                {
                    "account_code": acc.code if acc else None,
                    "account_name": item.account_name,
                    "debit": f"{item.debit:.2f}",
                    "credit": f"{item.credit:.2f}",
                }
            )

    decision = (
        "auto_post"
        if doc_type != DocType.UNKNOWN and len(journal_lines) >= 2
        else "needs_review"
    )
    latency_ms = int((time.perf_counter() - start) * 1000)

    return {
        "doc_type": doc_type.value,
        "fields": fields,
        "journal_lines": journal_lines,
        "decision": decision,
        "ocr_text": text,
        "tokens_in": 0,
        "tokens_out": 0,
        "model_name": None,
        "latency_ms": latency_ms,
    }
