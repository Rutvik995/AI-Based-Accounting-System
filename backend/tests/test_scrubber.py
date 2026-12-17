from __future__ import annotations

import uuid

from app.core.scrubber import scrub_data, scrub_text


def test_scrub_long_digit_runs_and_grouped_accounts() -> None:
    text = "Credit A/c No 123456789012 or formatted 9988 7766 5544 and ref 123456789"
    out = scrub_text(text)
    assert "123456789012" not in out
    assert "9988 7766 5544" not in out
    assert "123456789" not in out
    assert "[REDACTED_DIGITS]" in out


def test_scrub_pan_without_breaking_gstin_or_words() -> None:
    text = "PAN ABCDE1234F GSTIN 27AAPFU0939F1ZV Cheque 445566 Date 2026-12-17"
    out = scrub_text(text)
    assert "ABCDE1234F" not in out
    assert "[REDACTED_PAN]" in out
    # Valid 15-char GSTIN, 6-digit cheque number, and ISO date stay intact
    assert "27AAPFU0939F1ZV" in out
    assert "445566" in out
    assert "2026-12-17" in out


def test_scrub_micr_patterns() -> None:
    text = "Bottom band \u2448123456\u2448 400002019\u2446 001234\u2448 29 and MICR: 400002019 123456"
    out = scrub_text(text)
    assert "400002019" not in out
    assert "[REDACTED_MICR]" in out


def test_scrub_preserves_uuids_and_recurses() -> None:
    uid = uuid.UUID("dbbf8825-1cd1-4601-9fe3-753cd5bd961d")
    payload = {
        "document_id": uid,
        "notes": ["Account 987654321098", {"pan": "BGLPK1234Z"}],
        "nested": ("2026-12-17", 1180.0),
    }
    scrubbed = scrub_data(payload)
    assert scrubbed["document_id"] == str(uid)
    assert "987654321098" not in scrubbed["notes"][0]
    assert "BGLPK1234Z" not in scrubbed["notes"][1]["pan"]
    assert scrubbed["nested"] == ["2026-12-17", 1180.0]
