from __future__ import annotations

from datetime import date, datetime
from decimal import Decimal
from typing import Any, TypedDict


class ValidationResult(TypedDict):
    check: str
    passed: bool
    detail: str


def make_result(check: str, passed: bool, detail: str) -> ValidationResult:
    """Construct a standard validator result dict."""
    return {"check": check, "passed": passed, "detail": detail}


def to_decimal(value: Any) -> Decimal | None:
    """Convert numeric/string values safely to Decimal without using float arithmetic."""
    if value is None or value == "":
        return None
    if isinstance(value, bool):
        return None
    if isinstance(value, Decimal):
        return value
    if isinstance(value, int):
        return Decimal(value)
    if isinstance(value, str):
        cleaned = value.strip().replace(",", "")
        if not cleaned:
            return None
        return Decimal(cleaned)
    return Decimal(str(value))


def parse_date_value(value: Any) -> date | None:
    """Parse date, ISO YYYY-MM-DD, or Indian DD/MM/YYYY / DD-MM-YYYY strings."""
    if value is None or value == "":
        return None
    if isinstance(value, datetime):
        return value.date()
    if isinstance(value, date):
        return value
    if isinstance(value, str):
        text = value.strip()
        for fmt in ("%Y-%m-%d", "%d/%m/%Y", "%d-%m-%Y", "%d.%m.%Y"):
            try:
                return datetime.strptime(text, fmt).date()
            except ValueError:
                continue
    return None
