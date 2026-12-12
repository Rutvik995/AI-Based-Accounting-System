from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from typing import Any

from rapidfuzz import fuzz
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.models.entities import Account, AgentEvent, Document, Extraction
from app.models.enums import DocStatus, TxnDirection
from app.prompts import load_prompt
from app.schemas.mapping import MappedJournalLine, MappingDecision, MappingResult
from app.services.embeddings import EmbeddingService, build_memory_text
from app.services.ledger import LedgerValidationError, default_entry
from app.services.llm import GroqLLMService, LLMValidationError
from app.services.memory import SimilarExample, search_similar

MAP_PROMPT_NAME = "map_accounting_v1"
DEFAULT_SIMILARITY_THRESHOLD = 0.85
ZERO = Decimal("0.00")


def _to_decimal_or_zero(value: Any) -> Decimal:
    if value is None or value == "" or isinstance(value, bool):
        return ZERO
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value).replace(",", "").strip())


def _extract_amount_and_tax(fields: dict[str, Any]) -> tuple[Decimal, Decimal]:
    """Extract total amount and tax as Decimal from normalized extraction fields."""
    if "total_amount" in fields and fields["total_amount"] is not None:
        amount = _to_decimal_or_zero(fields["total_amount"])
        if fields.get("total_tax") is not None:
            tax = _to_decimal_or_zero(fields["total_tax"])
        else:
            tax = (
                _to_decimal_or_zero(fields.get("cgst"))
                + _to_decimal_or_zero(fields.get("sgst"))
                + _to_decimal_or_zero(fields.get("igst"))
            )
        return amount, tax

    if "amount_in_figures" in fields and fields["amount_in_figures"] is not None:
        return _to_decimal_or_zero(fields["amount_in_figures"]), ZERO

    if "amount" in fields and fields["amount"] is not None:
        return _to_decimal_or_zero(fields["amount"]), ZERO

    rows = fields.get("rows") or []
    if rows:
        first = rows[0]
        if first.get("amount") is not None:
            return _to_decimal_or_zero(first["amount"]), ZERO
        if first.get("debit") is not None and _to_decimal_or_zero(first["debit"]) > ZERO:
            return _to_decimal_or_zero(first["debit"]), ZERO
        if first.get("credit") is not None and _to_decimal_or_zero(first["credit"]) > ZERO:
            return _to_decimal_or_zero(first["credit"]), ZERO

    return ZERO, ZERO


def _extract_counterparty_and_description(fields: dict[str, Any]) -> tuple[str | None, str | None]:
    counterparty = (
        fields.get("vendor_name")
        or fields.get("payee_name")
        or fields.get("counterparty")
        or fields.get("account_holder")
    )
    items = fields.get("line_items") or []
    item_desc = ", ".join(
        str(it["description"]) for it in items if isinstance(it, dict) and it.get("description")
    )
    description = (
        fields.get("description")
        or item_desc
        or fields.get("invoice_number")
        or fields.get("payment_method")
    )
    if not description and fields.get("rows"):
        first_row = fields["rows"][0]
        if isinstance(first_row, dict):
            description = first_row.get("description")
    return (
        str(counterparty).strip() if counterparty else None,
        str(description).strip() if description else None,
    )


def _enum_str(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _format_coa(accounts: Sequence[Account]) -> str:
    return "\n".join(
        f"- {acc.code} | {acc.name} | {_enum_str(acc.type)}" for acc in accounts
    )


def _format_examples(examples: Sequence[SimilarExample]) -> str:
    if not examples:
        return "(none)"
    lines: list[str] = []
    for idx, sim in enumerate(examples, start=1):
        ex = sim.example
        lines.append(
            f"{idx}. similarity={sim.similarity:.3f} | counterparty={ex.counterparty or '-'} | "
            f"description={ex.description or '-'} | direction={_enum_str(ex.direction)} | "
            f"category={ex.category or '-'} | "
            f"debit={sim.debit_account_code or '?'} ({sim.debit_account_name or '?'}) | "
            f"credit={sim.credit_account_code or '?'} ({sim.credit_account_name or '?'})"
        )
    return "\n".join(lines)


def _find_matching_example(
    examples: Sequence[SimilarExample],
    counterparty: str | None,
    threshold: float,
) -> SimilarExample | None:
    if not counterparty:
        return None
    target = counterparty.strip().lower()
    if not target:
        return None
    for sim in examples:
        if sim.similarity < threshold:
            continue
        ex_cp = (sim.example.counterparty or "").strip().lower()
        if not ex_cp:
            continue
        if ex_cp == target or fuzz.ratio(ex_cp, target) >= 90:
            return sim
    return None


def _validate_decision_codes(
    decision: MappingDecision,
    accounts_by_code: dict[str, Account],
    *,
    has_tax: bool,
) -> list[str]:
    missing: list[str] = []
    if decision.primary_account_code not in accounts_by_code:
        missing.append(f"primary_account_code={decision.primary_account_code!r}")
    if decision.payment_account_code not in accounts_by_code:
        missing.append(f"payment_account_code={decision.payment_account_code!r}")
    if has_tax and decision.tax_account_code is not None:
        if decision.tax_account_code not in accounts_by_code:
            missing.append(f"tax_account_code={decision.tax_account_code!r}")
    return missing


def _build_lines_from_decision(
    decision: MappingDecision,
    accounts_by_code: dict[str, Account],
    accounts_by_name: dict[str, Account],
    *,
    amount: Decimal,
    tax: Decimal,
) -> list[MappedJournalLine]:
    primary_acc = accounts_by_code[decision.primary_account_code]
    payment_acc = accounts_by_code[decision.payment_account_code]

    # Compute exact Decimal amounts via default_entry (never LLM-computed)
    template_lines = default_entry(
        direction=decision.direction,
        category=decision.category,
        amount=amount,
        tax=tax,
    )

    tax_acc: Account | None = None
    if tax > ZERO:
        if decision.tax_account_code and decision.tax_account_code in accounts_by_code:
            tax_acc = accounts_by_code[decision.tax_account_code]
        else:
            default_tax_name = (
                "GST Input" if decision.direction == TxnDirection.SENT else "GST Output"
            )
            tax_acc = accounts_by_name.get(default_tax_name)
        if tax_acc is None:
            raise LedgerValidationError("Tax account not found in organization chart of accounts")

    mapped: list[MappedJournalLine] = []
    for tmpl in template_lines:
        if tmpl.account_name == "Bank":
            target = payment_acc
        elif tmpl.account_name in ("GST Input", "GST Output"):
            assert tax_acc is not None
            target = tax_acc
        else:
            target = primary_acc

        mapped.append(
            MappedJournalLine(
                account_id=target.id,
                account_code=target.code,
                account_name=target.name,
                debit=tmpl.debit,
                credit=tmpl.credit,
            )
        )
    return mapped


def map_extraction_to_entry(
    db: Session,
    document: Document,
    extraction: Extraction,
    *,
    llm: GroqLLMService | None = None,
    embedder: EmbeddingService | None = None,
    k: int = 5,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
    direction_override: TxnDirection | None = None,
    fields_override: dict[str, Any] | None = None,
    cache_suffix: str = "",
    record_event: bool = True,
) -> MappingResult:
    """Map extracted fields to a balanced double-entry using COA + pgvector memory + Groq TEXT model."""
    org_id = document.org_id
    fields: dict[str, Any] = dict(
        fields_override if fields_override is not None else (extraction.fields or {})
    )
    amount, tax = _extract_amount_and_tax(fields)
    if amount <= ZERO:
        document.status = DocStatus.NEEDS_REVIEW
        reason = f"Cannot map extraction {extraction.id}: missing or non-positive amount ({amount})"
        if record_event:
            db.add(
                AgentEvent(
                    document_id=document.id,
                    node="map",
                    status="error",
                    input_summary={"extraction_id": str(extraction.id)},
                    error=reason,
                )
            )
            db.flush()
        return MappingResult(
            direction=direction_override or TxnDirection.SENT,
            category="Miscellaneous Expense",
            lines=[],
            reason=reason,
            needs_review=True,
        )

    org_accounts = db.scalars(
        select(Account)
        .where(Account.org_id == org_id, Account.is_active.is_(True))
        .order_by(Account.code.asc())
    ).all()
    accounts_by_code = {acc.code: acc for acc in org_accounts}
    accounts_by_name = {acc.name: acc for acc in org_accounts}

    counterparty, description = _extract_counterparty_and_description(fields)
    hint_direction = (
        direction_override.value
        if direction_override is not None
        else (
            str(fields.get("direction"))
            if fields.get("direction")
            else (
                "received"
                if fields.get("rows") and fields["rows"][0].get("direction") == "received"
                else ""
            )
        )
    )
    query_text = build_memory_text(
        counterparty=counterparty,
        description=description,
        direction=hint_direction or None,
    )

    similar_examples = search_similar(
        db,
        org_id,
        query_text,
        k=k,
        embedder=embedder,
    )
    strong_match = _find_matching_example(similar_examples, counterparty, similarity_threshold)

    prompt_template, prompt_version = load_prompt(MAP_PROMPT_NAME)
    base_prompt = (
        prompt_template.replace("{extracted_fields_json}", json.dumps(fields, indent=2, default=str))
        .replace("{chart_of_accounts}", _format_coa(org_accounts))
        .replace("{similar_examples}", _format_examples(similar_examples))
    )

    service = llm or GroqLLMService()
    total_tokens_in = 0
    total_tokens_out = 0
    total_latency_ms = 0
    last_error: str | None = None
    decision: MappingDecision | None = None
    model_used: str | None = None
    retried = False

    for attempt in range(2):  # initial attempt + at most 1 retry on invalid account code
        attempt_prompt = base_prompt
        attempt_version = prompt_version
        if attempt == 1 and last_error is not None:
            retried = True
            attempt_version = f"{prompt_version}#acct_retry_1"
            valid_codes = ", ".join(sorted(accounts_by_code))
            attempt_prompt = (
                f"{base_prompt}\n\n"
                f"CORRECTION REQUIRED: Your previous choice used unknown account code(s): {last_error}. "
                f"You MUST choose only from these valid codes: {valid_codes}."
            )

        try:
            llm_res = service.call_json(
                prompt=attempt_prompt,
                prompt_version=attempt_version,
                schema=MappingDecision,
                file_sha256=f"map:{document.sha256}:{extraction.version}{cache_suffix}",
                image_paths=None,  # forces GROQ_TEXT_MODEL
            )
        except LLMValidationError as exc:
            total_tokens_in += exc.tokens_in
            total_tokens_out += exc.tokens_out
            total_latency_ms += exc.latency_ms
            last_error = str(exc)
            break

        total_tokens_in += llm_res.tokens_in
        total_tokens_out += llm_res.tokens_out
        total_latency_ms += llm_res.latency_ms
        model_used = llm_res.model_name

        missing_codes = _validate_decision_codes(
            llm_res.parsed,
            accounts_by_code,
            has_tax=(tax > ZERO),
        )
        if not missing_codes:
            decision = llm_res.parsed
            if direction_override is not None:
                decision = decision.model_copy(update={"direction": direction_override})
            break
        last_error = ", ".join(missing_codes)

    if decision is None:
        document.status = DocStatus.NEEDS_REVIEW
        reason = f"Mapping failed validation after retry ({last_error}); flagged for human review."
        if record_event:
            db.add(
                AgentEvent(
                    document_id=document.id,
                    node="map",
                    status="error",
                    input_summary={
                        "extraction_id": str(extraction.id),
                        "examples_retrieved": len(similar_examples),
                    },
                    output_summary={"retried": retried},
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    duration_ms=total_latency_ms,
                    error=reason,
                )
            )
            db.flush()
        return MappingResult(
            direction=direction_override or TxnDirection.SENT,
            category="Miscellaneous Expense",
            lines=[],
            reason=reason,
            needs_review=True,
            model_name=model_used,
            prompt_version=prompt_version,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            latency_ms=total_latency_ms,
        )

    try:
        lines = _build_lines_from_decision(
            decision,
            accounts_by_code,
            accounts_by_name,
            amount=amount,
            tax=tax,
        )
    except LedgerValidationError as exc:
        document.status = DocStatus.NEEDS_REVIEW
        reason = f"Failed to build balanced lines: {exc}"
        if record_event:
            db.add(
                AgentEvent(
                    document_id=document.id,
                    node="map",
                    status="error",
                    input_summary={"extraction_id": str(extraction.id)},
                    tokens_in=total_tokens_in,
                    tokens_out=total_tokens_out,
                    duration_ms=total_latency_ms,
                    error=reason,
                )
            )
            db.flush()
        return MappingResult(
            direction=decision.direction,
            category=decision.category,
            lines=[],
            reason=reason,
            needs_review=True,
            model_name=model_used,
            prompt_version=prompt_version,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            latency_ms=total_latency_ms,
        )

    reason_text = decision.reason.strip()
    if strong_match is not None:
        cp_label = strong_match.example.counterparty or counterparty or ""
        if "similar" not in reason_text.lower() and cp_label.lower() not in reason_text.lower():
            reason_text = (
                f"{reason_text} (Matches similar past entry for '{cp_label}', "
                f"similarity={strong_match.similarity:.2f})."
            ).strip()

    if record_event:
        db.add(
            AgentEvent(
                document_id=document.id,
                node="map",
                status="retry" if retried else "ok",
                input_summary={
                    "extraction_id": str(extraction.id),
                    "examples_retrieved": len(similar_examples),
                    "strong_match_id": str(strong_match.example.id) if strong_match else None,
                },
                output_summary={
                    "direction": decision.direction.value,
                    "category": decision.category,
                    "primary_account_code": decision.primary_account_code,
                    "payment_account_code": decision.payment_account_code,
                    "retried": retried,
                },
                tokens_in=total_tokens_in,
                tokens_out=total_tokens_out,
                duration_ms=total_latency_ms,
            )
        )
        db.flush()

    return MappingResult(
        direction=decision.direction,
        category=decision.category,
        lines=lines,
        reason=reason_text,
        needs_review=False,
        matched_example_id=strong_match.example.id if strong_match else None,
        matched_similarity=strong_match.similarity if strong_match else None,
        model_name=model_used,
        prompt_version=prompt_version,
        tokens_in=total_tokens_in,
        tokens_out=total_tokens_out,
        latency_ms=total_latency_ms,
    )


def map_rows_to_entries(
    db: Session,
    document: Document,
    extraction: Extraction,
    *,
    llm: GroqLLMService | None = None,
    embedder: EmbeddingService | None = None,
    k: int = 5,
    similarity_threshold: float = DEFAULT_SIMILARITY_THRESHOLD,
) -> list[dict[str, Any]]:
    """Map each row of a bank_statement or expense_list extraction to balanced journal lines."""
    fields = dict(extraction.fields or {})
    rows = list(fields.get("rows") or [])
    if not rows:
        return []

    org_accounts = db.scalars(
        select(Account)
        .where(Account.org_id == document.org_id, Account.is_active.is_(True))
    ).all()
    by_name = {acc.name: acc for acc in org_accounts}

    mapped_rows: list[dict[str, Any]] = []
    total_tokens_in = 0
    total_tokens_out = 0
    total_latency_ms = 0

    for idx, row in enumerate(rows):
        if not isinstance(row, dict):
            continue
        amt = _to_decimal_or_zero(row.get("amount"))
        row_dir = TxnDirection.SENT
        if amt > ZERO:
            raw_dir = str(row.get("direction") or "sent").strip().lower()
            row_dir = TxnDirection.RECEIVED if raw_dir == "received" else TxnDirection.SENT
        else:
            deb = _to_decimal_or_zero(row.get("debit"))
            cred = _to_decimal_or_zero(row.get("credit"))
            if deb > ZERO:
                amt = deb
                row_dir = TxnDirection.SENT
            elif cred > ZERO:
                amt = cred
                row_dir = TxnDirection.RECEIVED

        if amt <= ZERO:
            continue

        row_fields = {
            "date": row.get("date"),
            "description": row.get("description"),
            "counterparty": row.get("counterparty") or fields.get("account_holder"),
            "amount": str(amt),
            "direction": row_dir.value,
        }
        res = map_extraction_to_entry(
            db,
            document,
            extraction,
            llm=llm,
            embedder=embedder,
            k=k,
            similarity_threshold=similarity_threshold,
            direction_override=row_dir,
            fields_override=row_fields,
            cache_suffix=f":row_{idx}",
            record_event=False,
        )
        total_tokens_in += res.tokens_in
        total_tokens_out += res.tokens_out
        total_latency_ms += res.latency_ms

        lines_payload: list[dict[str, Any]] = []
        if res.lines:
            lines_payload = [ln.model_dump(mode="json") for ln in res.lines]
        else:
            # Deterministic fallback so human reviewer gets an editable balanced draft row
            fallback_cat = (
                "Other Income" if row_dir == TxnDirection.RECEIVED else "Miscellaneous Expense"
            )
            tmpl = default_entry(row_dir, fallback_cat, amt)
            for item in tmpl:
                acc = by_name.get(item.account_name or "")
                if acc is not None:
                    lines_payload.append(
                        {
                            "account_id": str(acc.id),
                            "account_code": acc.code,
                            "account_name": acc.name,
                            "debit": str(item.debit),
                            "credit": str(item.credit),
                        }
                    )

        mapped_rows.append(
            {
                "row_index": idx,
                "date": row.get("date"),
                "description": row.get("description"),
                "counterparty": row.get("counterparty"),
                "amount": str(amt),
                "direction": row_dir.value,
                "category": res.category,
                "reason": res.reason,
                "needs_review": res.needs_review,
                "lines": lines_payload,
            }
        )

    db.add(
        AgentEvent(
            document_id=document.id,
            node="map",
            status="ok",
            input_summary={"extraction_id": str(extraction.id), "rows_total": len(rows)},
            output_summary={"rows_mapped": len(mapped_rows)},
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            duration_ms=total_latency_ms,
        )
    )
    db.flush()
    return mapped_rows
