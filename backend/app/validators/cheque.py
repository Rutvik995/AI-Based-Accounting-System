from __future__ import annotations

import calendar
import re
from datetime import date, timedelta
from decimal import Decimal
from typing import Any

from app.validators.types import ValidationResult, make_result, parse_date_value, to_decimal

_UNITS: dict[str, int] = {
    "zero": 0,
    "one": 1,
    "two": 2,
    "three": 3,
    "four": 4,
    "five": 5,
    "six": 6,
    "seven": 7,
    "eight": 8,
    "nine": 9,
    "ten": 10,
    "eleven": 11,
    "twelve": 12,
    "thirteen": 13,
    "fourteen": 14,
    "fifteen": 15,
    "sixteen": 16,
    "seventeen": 17,
    "eighteen": 18,
    "nineteen": 19,
}

_TENS: dict[str, int] = {
    "twenty": 20,
    "thirty": 30,
    "forty": 40,
    "fourty": 40,
    "fifty": 50,
    "sixty": 60,
    "seventy": 70,
    "eighty": 80,
    "ninety": 90,
}

_SCALES: dict[str, int] = {
    "thousand": 1_000,
    "thousands": 1_000,
    "lakh": 100_000,
    "lakhs": 100_000,
    "lac": 100_000,
    "lacs": 100_000,
    "crore": 10_000_000,
    "crores": 10_000_000,
}

_IGNORED_WORDS = frozenset({"rupees", "rupee", "rs", "inr", "only", "and"})
_SEPARATORS = frozenset({"and", "rupees", "rupee", "rs", "inr"})


def _parse_indian_int(tokens: list[str]) -> int:
    """Parse a sequence of English/Indian number words into an integer."""
    total = 0
    current = 0
    saw_number = False

    for token in tokens:
        if token in _IGNORED_WORDS:
            continue
        if token in _UNITS:
            current += _UNITS[token]
            saw_number = True
        elif token in _TENS:
            current += _TENS[token]
            saw_number = True
        elif token == "hundred":
            if current == 0:
                current = 1
            current *= 100
            saw_number = True
        elif token in _SCALES:
            if current == 0:
                current = 1
            total += current * _SCALES[token]
            current = 0
            saw_number = True
        else:
            raise ValueError(f"Unrecognized number word: {token!r}")

    if not saw_number:
        raise ValueError("No numeric words found")
    return total + current


def indian_words_to_decimal(words: str) -> Decimal:
    """Convert Indian-English cheque amount words (lakh/crore/rupees/paise) to Decimal."""
    if not words or not words.strip():
        raise ValueError("Amount in words is empty")

    cleaned = words.lower()
    cleaned = re.sub(r"[-,/]", " ", cleaned)
    cleaned = re.sub(r"[^a-z\s]", " ", cleaned)
    tokens = [tok for tok in cleaned.split() if tok]
    if not tokens:
        raise ValueError("Amount in words contains no valid words")

    paise_idx = None
    for idx, tok in enumerate(tokens):
        if tok in ("paise", "paisa"):
            paise_idx = idx
            break

    if paise_idx is not None:
        sep_idx = -1
        for i in range(paise_idx - 1, -1, -1):
            if tokens[i] in _SEPARATORS:
                sep_idx = i
                break
        if sep_idx >= 0:
            rupees_tokens = tokens[:sep_idx]
            paise_tokens = tokens[sep_idx + 1 : paise_idx]
        else:
            rupees_tokens = []
            paise_tokens = tokens[:paise_idx]

        # Ensure trailing noise after 'paise' is only ignored words like 'only'
        trailing = [t for t in tokens[paise_idx + 1 :] if t not in _IGNORED_WORDS]
        if trailing:
            raise ValueError(f"Unexpected words after paise: {trailing}")

        rupees_val = _parse_indian_int(rupees_tokens) if any(
            t not in _IGNORED_WORDS for t in rupees_tokens
        ) else 0
        paise_val = _parse_indian_int(paise_tokens)
        if not 0 <= paise_val < 100:
            raise ValueError(f"Paise value out of range (0-99): {paise_val}")
        return (Decimal(rupees_val) + (Decimal(paise_val) / Decimal("100"))).quantize(
            Decimal("0.01")
        )

    rupees_val = _parse_indian_int(tokens)
    return Decimal(rupees_val).quantize(Decimal("0.01"))


def validate_cheque_amount_match(
    amount_in_words: str | None,
    amount_in_figures: Any,
    *,
    tolerance: Decimal = Decimal("0.01"),
) -> ValidationResult:
    """Verify cheque amount_in_words (Indian numbering) matches amount_in_figures."""
    figures = to_decimal(amount_in_figures)
    if figures is None:
        return make_result("cheque_amount_match", False, "amount_in_figures is missing")
    if not amount_in_words or not str(amount_in_words).strip():
        return make_result("cheque_amount_match", False, "amount_in_words is missing")

    try:
        parsed_words = indian_words_to_decimal(str(amount_in_words))
    except ValueError as exc:
        return make_result(
            "cheque_amount_match",
            False,
            f"Could not parse amount_in_words ({amount_in_words!r}): {exc}",
        )

    if abs(parsed_words - figures) > tolerance:
        return make_result(
            "cheque_amount_match",
            False,
            f"Mismatch: amount_in_words={parsed_words} vs amount_in_figures={figures}",
        )

    return make_result(
        "cheque_amount_match",
        True,
        f"Words ({parsed_words}) match figures ({figures})",
    )


def _subtract_months(ref_date: date, months: int) -> date:
    total_months = ref_date.year * 12 + (ref_date.month - 1) - months
    year, month_zero = divmod(total_months, 12)
    month = month_zero + 1
    last_day = calendar.monthrange(year, month)[1]
    return date(year, month, min(ref_date.day, last_day))


def validate_cheque_validity(
    cheque_date: Any,
    *,
    max_age_months: int = 3,
    max_post_dated_days: int = 0,
    today: date | None = None,
) -> ValidationResult:
    """Check cheque is not stale (> 3 months old) and not post-dated beyond allowance."""
    if cheque_date is None or cheque_date == "":
        return make_result("cheque_validity", False, "cheque_date is missing")

    parsed = parse_date_value(cheque_date)
    if parsed is None:
        return make_result("cheque_validity", False, f"Unparseable cheque_date: {cheque_date!r}")

    ref_today = today or date.today()
    stale_cutoff = _subtract_months(ref_today, max_age_months)
    if parsed < stale_cutoff:
        return make_result(
            "cheque_validity",
            False,
            f"Stale cheque: date {parsed.isoformat()} is older than {max_age_months} months "
            f"(cutoff={stale_cutoff.isoformat()})",
        )

    max_future = ref_today + timedelta(days=max_post_dated_days)
    if parsed > max_future:
        return make_result(
            "cheque_validity",
            False,
            f"Post-dated cheque: date {parsed.isoformat()} exceeds allowed limit {max_future.isoformat()}",
        )

    return make_result("cheque_validity", True, f"Cheque date {parsed.isoformat()} is valid")
