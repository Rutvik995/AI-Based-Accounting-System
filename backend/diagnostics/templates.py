from __future__ import annotations

import argparse
import json
from decimal import Decimal, InvalidOperation
from pathlib import Path
from typing import Any

from app.models.enums import DocType
from app.validators.types import parse_date_value

SUPPORTED_SAMPLE_EXTS = {".png", ".jpg", ".jpeg", ".pdf"}

_DIR_TO_DOC_TYPE: dict[str, DocType] = {
    "cheque": DocType.CHEQUE,
    "receipt": DocType.RECEIPT,
    "invoice": DocType.INVOICE,
    "statement": DocType.BANK_STATEMENT,
    "bank_statement": DocType.BANK_STATEMENT,
    "expense_list": DocType.EXPENSE_LIST,
}

_REQUIRED_FIELDS_BY_TYPE: dict[DocType, tuple[str, ...]] = {
    DocType.CHEQUE: (
        "payee_name",
        "amount_in_figures",
        "amount_in_words",
        "cheque_date",
        "bank_name",
        "ifsc",
        "cheque_number",
    ),
    DocType.INVOICE: (
        "vendor_name",
        "invoice_number",
        "invoice_date",
        "subtotal",
        "total_tax",
        "total_amount",
        "payment_status",
    ),
    DocType.RECEIPT: (
        "vendor_name",
        "invoice_date",
        "total_amount",
        "payment_status",
    ),
    DocType.BANK_STATEMENT: ("row_count", "rows"),
    DocType.EXPENSE_LIST: ("row_count", "rows"),
}

_TEMPLATE_BODY_BY_TYPE: dict[DocType, dict[str, Any]] = {
    DocType.CHEQUE: {
        "payee_name": None,
        "amount_in_figures": None,
        "amount_in_words": None,
        "cheque_date": None,
        "bank_name": None,
        "ifsc": None,
        "cheque_number": None,
    },
    DocType.INVOICE: {
        "vendor_name": None,
        "vendor_gstin": None,
        "invoice_number": None,
        "invoice_date": None,
        "subtotal": None,
        "total_tax": None,
        "total_amount": None,
        "payment_status": None,
        "line_items": [{"description": None, "quantity": None, "unit_price": None, "amount": None}],
    },
    DocType.RECEIPT: {
        "vendor_name": None,
        "invoice_number": None,
        "invoice_date": None,
        "subtotal": None,
        "total_tax": None,
        "total_amount": None,
        "payment_status": None,
        "line_items": [{"description": None, "quantity": None, "unit_price": None, "amount": None}],
    },
    DocType.BANK_STATEMENT: {
        "row_count": None,
        "rows": [{"date": None, "description": None, "debit": None, "credit": None, "balance": None}],
    },
    DocType.EXPENSE_LIST: {
        "row_count": None,
        "rows": [{"date": None, "description": None, "amount": None, "direction": None}],
    },
}

_DATE_KEYS = {"cheque_date", "invoice_date", "due_date", "period_start", "period_end"}
_MONEY_KEYS = {"amount_in_figures", "subtotal", "total_tax", "total_amount", "cgst", "sgst", "igst"}


def generate_blank_templates(
    samples_dir: Path,
    *,
    reference_date: str = "2026-12-17",
    is_control: bool = False,
) -> list[Path]:
    """Create blank <image>.json templates for any unlabeled images under samples_dir."""
    root = Path(samples_dir)
    created: list[Path] = []
    if not root.exists():
        return created

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SAMPLE_EXTS:
            continue
        json_path = file_path.with_suffix(".json")
        if json_path.exists():
            continue

        dtype = _DIR_TO_DOC_TYPE.get(file_path.parent.name.lower(), DocType.UNKNOWN)
        fields_skeleton = json.loads(
            json.dumps(_TEMPLATE_BODY_BY_TYPE.get(dtype, {}))
        )
        template = {
            "doc_type": dtype.value,
            "is_control": is_control,
            "is_synthetic": False,
            "source": "real",
            "reference_date": reference_date,
            "actual_outcome_note": None,
            "fields": fields_skeleton,
        }
        json_path.write_text(json.dumps(template, indent=2) + "\n", encoding="utf-8")
        created.append(json_path)

    return created


def validate_sample_templates(samples_dir: Path) -> dict[str, Any]:
    """Inspect all sample images/PDFs + JSONs and report incomplete or malformed templates."""
    root = Path(samples_dir)
    if not root.exists():
        return {"total_images": 0, "ready": 0, "incomplete": [], "missing_json": []}

    missing_json: list[str] = []
    incomplete: list[dict[str, Any]] = []
    ready: list[str] = []

    for file_path in sorted(root.rglob("*")):
        if not file_path.is_file() or file_path.suffix.lower() not in SUPPORTED_SAMPLE_EXTS:
            continue
        rel_img = str(file_path.relative_to(root))
        json_path = file_path.with_suffix(".json")
        if not json_path.exists():
            missing_json.append(rel_img)
            continue

        issues: list[str] = []
        try:
            data = json.loads(json_path.read_text(encoding="utf-8"))
        except Exception as exc:
            incomplete.append({"sample": rel_img, "issues": [f"Invalid JSON: {exc}"]})
            continue

        raw_dt = str(data.get("doc_type") or "").lower()
        if raw_dt == "statement":
            raw_dt = "bank_statement"
        try:
            dtype = DocType(raw_dt)
        except ValueError:
            dtype = DocType.UNKNOWN

        if dtype == DocType.UNKNOWN:
            issues.append("doc_type is missing or 'unknown'")

        fields = data.get("fields")
        if not isinstance(fields, dict):
            issues.append("fields must be a JSON object")
            fields = {}

        for req_key in _REQUIRED_FIELDS_BY_TYPE.get(dtype, ()):
            val = fields.get(req_key)
            if val is None or val == "" or val == []:
                issues.append(f"missing/null required field '{req_key}'")
            elif req_key == "rows" and isinstance(val, list):
                first = val[0] if val else {}
                if not isinstance(first, dict) or first.get("date") is None or first.get("description") is None:
                    issues.append("rows[0] still has null placeholder values")

        for dkey in _DATE_KEYS:
            if fields.get(dkey) is not None and parse_date_value(fields[dkey]) is None:
                issues.append(f"invalid ISO date in '{dkey}': {fields[dkey]!r}")

        for mkey in _MONEY_KEYS:
            if fields.get(mkey) is not None:
                try:
                    Decimal(str(fields[mkey]).replace(",", "").strip())
                except (InvalidOperation, ValueError):
                    issues.append(f"invalid decimal amount in '{mkey}': {fields[mkey]!r}")

        if issues:
            incomplete.append({"sample": rel_img, "json": str(json_path.relative_to(root)), "issues": issues})
        else:
            ready.append(rel_img)

    return {
        "total_images": len(ready) + len(incomplete) + len(missing_json),
        "ready_count": len(ready),
        "incomplete_count": len(incomplete),
        "missing_json_count": len(missing_json),
        "missing_json": missing_json,
        "incomplete": incomplete,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate or validate ground-truth JSON templates")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_init = sub.add_parser("init", help="Generate blank templates for unlabeled sample images")
    p_init.add_argument("--samples", default="diagnostics/samples")
    p_init.add_argument("--reference-date", default="2026-12-17")

    p_val = sub.add_parser("validate", help="Report missing or incomplete ground-truth templates")
    p_val.add_argument("--samples", default="diagnostics/samples")

    args = parser.parse_args()
    if args.cmd == "init":
        created = generate_blank_templates(Path(args.samples), reference_date=args.reference_date)
        print(json.dumps({"created_count": len(created), "created": [str(p) for p in created]}, indent=2))
    else:
        report = validate_sample_templates(Path(args.samples))
        print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
