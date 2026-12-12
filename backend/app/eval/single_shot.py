from __future__ import annotations

from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from app.models.entities import Account
from app.models.enums import DocType
from app.prompts import load_prompt
from app.schemas.eval import SingleShotOutput
from app.services.llm import GroqLLMService, LLMValidationError
from app.services.preprocess import MAX_PAGES_PER_LLM_REQUEST


def _format_coa(accounts: Sequence[Account]) -> str:
    return "\n".join(
        f"- {acc.code} | {acc.name} | {acc.type.value if hasattr(acc.type, 'value') else acc.type}"
        for acc in accounts
    )


def run_baseline_single_shot(
    page_paths: Sequence[Path],
    file_sha256: str,
    accounts: Sequence[Account],
    *,
    llm: GroqLLMService | None = None,
) -> dict[str, Any]:
    """Baseline: single VLM call for classification, fields, and entry (no validators/OCR/memory)."""
    service = llm or GroqLLMService()
    prompt_tpl, prompt_version = load_prompt("single_shot_v1")
    prompt = prompt_tpl.replace("{chart_of_accounts}", _format_coa(accounts))
    images = [Path(p) for p in page_paths[:MAX_PAGES_PER_LLM_REQUEST]]
    by_code = {acc.code: acc for acc in accounts}

    try:
        res = service.call_json(
            prompt=prompt,
            prompt_version=prompt_version,
            schema=SingleShotOutput,
            file_sha256=f"single_shot:{file_sha256}",
            image_paths=images,
        )
    except LLMValidationError as exc:
        return {
            "doc_type": DocType.UNKNOWN.value,
            "fields": {},
            "journal_lines": [],
            "decision": "needs_review",
            "tokens_in": exc.tokens_in,
            "tokens_out": exc.tokens_out,
            "model_name": None,
            "latency_ms": exc.latency_ms,
            "error": str(exc),
        }

    parsed = res.parsed
    lines_out: list[dict[str, Any]] = []
    total_debit = Decimal("0.00")
    total_credit = Decimal("0.00")
    codes_valid = len(parsed.journal_lines) >= 2

    for ln in parsed.journal_lines:
        code = (ln.account_code or "").strip()
        acc = by_code.get(code)
        if acc is None:
            codes_valid = False
        total_debit += ln.debit
        total_credit += ln.credit
        lines_out.append(
            {
                "account_code": code,
                "account_name": acc.name if acc else ln.account_name,
                "debit": f"{ln.debit:.2f}",
                "credit": f"{ln.credit:.2f}",
            }
        )

    balanced = codes_valid and total_debit > Decimal("0.00") and total_debit == total_credit
    decision = (
        "auto_post"
        if parsed.doc_type != DocType.UNKNOWN and balanced
        else "needs_review"
    )

    return {
        "doc_type": parsed.doc_type.value,
        "fields": parsed.fields,
        "journal_lines": lines_out,
        "decision": decision,
        "tokens_in": res.tokens_in,
        "tokens_out": res.tokens_out,
        "model_name": res.model_name,
        "latency_ms": res.latency_ms,
    }
