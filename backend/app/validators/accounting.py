from __future__ import annotations

import re
from collections.abc import Mapping
from datetime import date
from decimal import Decimal
from typing import Any

from app.validators.types import ValidationResult, make_result, parse_date_value, to_decimal

DEFAULT_TOLERANCE = Decimal("0.01")
GSTIN_CHARSET = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZ"
VALID_GST_STATE_CODES: frozenset[str] = frozenset(
    {f"{i:02d}" for i in range(1, 39)} | {"97", "99"}
)
GSTIN_PATTERN = re.compile(r"^[0-9]{2}[A-Z]{5}[0-9]{4}[A-Z][1-9A-Z]Z[0-9A-Z]$")


def _extract_field(obj: Any, key: str) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key)
    return getattr(obj, key, None)


def validate_totals(
    data: Any,
    *,
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> ValidationResult:
    """Check sum(line_items.amount) == subtotal and subtotal + total_tax == total_amount."""
    line_items = _extract_field(data, "line_items") or []
    subtotal = to_decimal(_extract_field(data, "subtotal"))
    total_tax = to_decimal(_extract_field(data, "total_tax"))
    total_amount = to_decimal(_extract_field(data, "total_amount"))

    if total_amount is None:
        return make_result("totals", False, "total_amount is missing")

    line_amounts: list[Decimal] = []
    for item in line_items:
        amt = to_decimal(_extract_field(item, "amount"))
        if amt is not None:
            line_amounts.append(amt)

    errors: list[str] = []

    if line_amounts and subtotal is not None:
        lines_sum = sum(line_amounts, Decimal("0"))
        if abs(lines_sum - subtotal) > tolerance:
            errors.append(
                f"sum(line_items)={lines_sum} differs from subtotal={subtotal}"
            )

    effective_subtotal = subtotal
    if effective_subtotal is None and line_amounts:
        effective_subtotal = sum(line_amounts, Decimal("0"))

    if effective_subtotal is not None:
        effective_tax = total_tax if total_tax is not None else Decimal("0")
        expected_total = effective_subtotal + effective_tax
        if abs(expected_total - total_amount) > tolerance:
            errors.append(
                f"subtotal({effective_subtotal}) + total_tax({effective_tax})="
                f"{expected_total} differs from total_amount={total_amount}"
            )

    if errors:
        return make_result("totals", False, "; ".join(errors))
    return make_result(
        "totals",
        True,
        f"Totals match within tolerance {tolerance} (total_amount={total_amount})",
    )


def validate_tax_split(
    data: Any,
    *,
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> ValidationResult:
    """Check cgst + sgst + igst == total_tax using Decimal arithmetic."""
    cgst = to_decimal(_extract_field(data, "cgst"))
    sgst = to_decimal(_extract_field(data, "sgst"))
    igst = to_decimal(_extract_field(data, "igst"))
    total_tax = to_decimal(_extract_field(data, "total_tax"))

    components = [cgst, sgst, igst]
    has_components = any(c is not None for c in components)

    if total_tax is None and not has_components:
        return make_result("tax_split", True, "No tax fields present")

    if has_components and total_tax is None:
        return make_result(
            "tax_split", False, "Tax components (cgst/sgst/igst) present but total_tax is missing"
        )

    assert total_tax is not None
    if not has_components:
        return make_result(
            "tax_split",
            True,
            f"Only total_tax={total_tax} provided; no cgst/sgst/igst breakdown to contradict",
        )

    component_sum = (
        (cgst or Decimal("0")) + (sgst or Decimal("0")) + (igst or Decimal("0"))
    )
    if abs(component_sum - total_tax) > tolerance:
        return make_result(
            "tax_split",
            False,
            f"cgst({cgst or 0}) + sgst({sgst or 0}) + igst({igst or 0})="
            f"{component_sum} differs from total_tax={total_tax}",
        )

    return make_result(
        "tax_split",
        True,
        f"Tax split sums to {component_sum} == total_tax ({total_tax})",
    )


def _subtract_years(ref_date: date, years: int) -> date:
    try:
        return ref_date.replace(year=ref_date.year - years)
    except ValueError:
        # Handle Feb 29 -> Feb 28 on non-leap year
        return date(ref_date.year - years, 2, 28)


def validate_date_valid(
    value: Any,
    *,
    max_age_years: int = 5,
    today: date | None = None,
    check_name: str = "date_valid",
) -> ValidationResult:
    """Validate that a date parses, is not in the future, and is within max_age_years."""
    if value is None or value == "":
        return make_result(check_name, False, "Date is missing")

    parsed = parse_date_value(value)
    if parsed is None:
        return make_result(check_name, False, f"Unparseable date: {value!r}")

    ref_today = today or date.today()
    if parsed > ref_today:
        return make_result(
            check_name, False, f"Date {parsed.isoformat()} is in the future (today={ref_today.isoformat()})"
        )

    min_allowed = _subtract_years(ref_today, max_age_years)
    if parsed < min_allowed:
        return make_result(
            check_name,
            False,
            f"Date {parsed.isoformat()} is older than {max_age_years} years (cutoff={min_allowed.isoformat()})",
        )

    return make_result(check_name, True, f"Valid date {parsed.isoformat()}")


def compute_gstin_check_digit(prefix14: str) -> str:
    """Compute the 15th check digit for the first 14 characters of an Indian GSTIN."""
    total = 0
    for idx, ch in enumerate(prefix14):
        val = GSTIN_CHARSET.index(ch)
        factor = 1 if idx % 2 == 0 else 2
        prod = val * factor
        total += (prod // 36) + (prod % 36)
    remainder = total % 36
    check_val = (36 - remainder) % 36
    return GSTIN_CHARSET[check_val]


def validate_gstin(
    gstin: str | None,
    *,
    check_name: str = "gstin",
    required: bool = False,
) -> ValidationResult:
    """Validate 15-char format, Indian state code, and GSTIN mod-36 check digit."""
    if gstin is None or str(gstin).strip() == "":
        if required:
            return make_result(check_name, False, "GSTIN is missing")
        return make_result(check_name, True, "GSTIN not provided (optional)")

    code = str(gstin).strip().upper()
    if len(code) != 15:
        return make_result(check_name, False, f"GSTIN {code!r} must be 15 characters (got {len(code)})")

    state_code = code[:2]
    if state_code not in VALID_GST_STATE_CODES:
        return make_result(check_name, False, f"Invalid GSTIN state code {state_code!r}")

    if not GSTIN_PATTERN.match(code):
        return make_result(check_name, False, f"GSTIN {code!r} does not match expected alphanumeric structure")

    expected_check = compute_gstin_check_digit(code[:14])
    if code[14] != expected_check:
        return make_result(
            check_name,
            False,
            f"Invalid GSTIN check digit {code[14]!r} (expected {expected_check!r})",
        )

    return make_result(check_name, True, f"Valid GSTIN {code}")


def validate_running_balance(
    rows: list[Any] | tuple[Any, ...],
    *,
    tolerance: Decimal = DEFAULT_TOLERANCE,
) -> ValidationResult:
    """Verify consecutive bank statement rows satisfy prev_balance + credit - debit == balance."""
    if not rows:
        return make_result("running_balance", False, "No statement rows provided")

    mismatches: list[str] = []
    comparisons = 0
    prev_balance: Decimal | None = None

    for idx, row in enumerate(rows):
        debit = to_decimal(_extract_field(row, "debit")) or Decimal("0.00")
        credit = to_decimal(_extract_field(row, "credit")) or Decimal("0.00")
        balance = to_decimal(_extract_field(row, "balance"))

        if debit > Decimal("0.00") and credit > Decimal("0.00"):
            mismatches.append(f"row {idx}: both debit ({debit}) and credit ({credit}) > 0")

        if prev_balance is not None and balance is not None:
            comparisons += 1
            expected = prev_balance + credit - debit
            if abs(expected - balance) > tolerance:
                mismatches.append(
                    f"row {idx}: balance {balance} != expected {expected}"
                )

        if balance is not None:
            prev_balance = balance

    if mismatches:
        return make_result("running_balance", False, "; ".join(mismatches))
    if comparisons == 0:
        return make_result(
            "running_balance",
            True,
            "Fewer than 2 rows contain balance snapshots; no inconsistency found",
        )
    return make_result(
        "running_balance",
        True,
        f"Running balance consistent across {comparisons} transition(s)",
    )
