from __future__ import annotations

import re
import uuid
from typing import Any

# Preserve canonical UUIDs so IDs stay traceable in diagnostic logs without leaking account digits.
_UUID_RE = re.compile(
    r"\b[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}\b"
)
# MICR band symbols (Unicode E-13B U+2446..U+244A) or explicit MICR label followed by code/digits.
_MICR_SYMBOL_RE = re.compile(r"[\u2446-\u244a][0-9\s\-\u2446-\u244a]{4,}")
_MICR_LABEL_RE = re.compile(r"(?i)\bMICR\b(?:\s*(?:code|no|number|#))?\s*[:\-]?\s*[0-9\s\-]{6,}")
# PAN format: 5 letters, 4 digits, 1 letter (standalone, not inside 15-char GSTIN like 27AAPFU0939F1ZV).
_PAN_RE = re.compile(r"(?<![A-Za-z0-9])[A-Za-z]{5}[0-9]{4}[A-Za-z](?![A-Za-z0-9])")
# Grouped account/card numbers separated by single spaces or dashes totaling >= 9 digits (avoid dates like 2026-12-17).
_GROUPED_DIGITS_RE = re.compile(r"(?<![0-9])(?:[0-9]{3,6}[ \-]){2,}[0-9]{2,6}(?![0-9])")
# Any contiguous run of 9 or more digits.
_LONG_DIGITS_RE = re.compile(r"[0-9]{9,}")

_DATE_OR_TIME_RE = re.compile(r"^\d{4}[- ]\d{2}[- ]\d{2}$|^\d{2}[- ]\d{2}[- ]\d{4}$")


def _mask_grouped_digits(match: re.Match[str]) -> str:
    raw = match.group(0)
    if _DATE_OR_TIME_RE.match(raw):
        return raw
    digit_count = sum(ch.isdigit() for ch in raw)
    if digit_count >= 9:
        return "[REDACTED_DIGITS]"
    return raw


def scrub_text(text: str) -> str:
    """Scrub >=9-digit runs, PAN-like strings, and MICR sequences from text."""
    if not text:
        return text

    preserved_uuids: list[str] = []

    def _stash_uuid(match: re.Match[str]) -> str:
        idx = len(preserved_uuids)
        preserved_uuids.append(match.group(0))
        return f"__UUID_TOKEN_{idx}__"

    cleaned = _UUID_RE.sub(_stash_uuid, text)
    cleaned = _MICR_SYMBOL_RE.sub("[REDACTED_MICR]", cleaned)
    cleaned = _MICR_LABEL_RE.sub("MICR: [REDACTED_MICR]", cleaned)
    cleaned = _PAN_RE.sub("[REDACTED_PAN]", cleaned)
    cleaned = _GROUPED_DIGITS_RE.sub(_mask_grouped_digits, cleaned)
    cleaned = _LONG_DIGITS_RE.sub("[REDACTED_DIGITS]", cleaned)

    for idx, original_uuid in enumerate(preserved_uuids):
        cleaned = cleaned.replace(f"__UUID_TOKEN_{idx}__", original_uuid)
    return cleaned


def scrub_data(value: Any) -> Any:
    """Recursively scrub sensitive digit, PAN, and MICR patterns in nested structures."""
    if isinstance(value, str):
        return scrub_text(value)
    if isinstance(value, uuid.UUID):
        return str(value)
    if isinstance(value, dict):
        return {scrub_data(k): scrub_data(v) for k, v in value.items()}
    if isinstance(value, list):
        return [scrub_data(item) for item in value]
    if isinstance(value, tuple):
        return [scrub_data(item) for item in value]
    return value
