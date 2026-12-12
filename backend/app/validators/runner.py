from __future__ import annotations

from datetime import date
from decimal import Decimal
from typing import Any

from sqlalchemy.orm import Session

from app.models.entities import AgentEvent, Document, Extraction
from app.models.enums import DocStatus, DocType
from app.services.confidence import (
    ConfidenceWeights,
    compute_overall_confidence,
    should_auto_post,
)
from app.services.ocr import OCRResult
from app.validators.accounting import (
    validate_date_valid,
    validate_gstin,
    validate_running_balance,
    validate_tax_split,
    validate_totals,
)
from app.validators.cheque import (
    validate_cheque_amount_match,
    validate_cheque_validity,
)
from app.validators.cross_check import evaluate_ocr_agreement, validate_duplicate
from app.validators.types import ValidationResult, make_result


def run_validators_for_extraction(
    document: Document,
    extraction: Extraction,
    *,
    db: Session | None = None,
    ocr_text: str | None = None,
    max_date_age_years: int = 5,
    max_cheque_age_months: int = 3,
    max_post_dated_days: int = 0,
    today: date | None = None,
) -> tuple[list[ValidationResult], float | None]:
    """Run all applicable deterministic validators on an Extraction record."""
    fields: dict[str, Any] = dict(extraction.fields or {})
    effective_ocr = ocr_text if ocr_text is not None else extraction.ocr_text
    results: list[ValidationResult] = []
    ocr_score: float | None = None

    if document.doc_type in (DocType.INVOICE, DocType.RECEIPT):
        results.append(validate_totals(fields))
        results.append(validate_tax_split(fields))
        results.append(
            validate_date_valid(
                fields.get("invoice_date"),
                max_age_years=max_date_age_years,
                today=today,
            )
        )
        results.append(validate_gstin(fields.get("vendor_gstin"), check_name="gstin"))
        if fields.get("buyer_gstin"):
            results.append(
                validate_gstin(fields.get("buyer_gstin"), check_name="buyer_gstin")
            )
        if effective_ocr is not None:
            ocr_res, ocr_score = evaluate_ocr_agreement(fields, effective_ocr)
            results.append(ocr_res)
        if db is not None:
            results.append(
                validate_duplicate(
                    db,
                    document.org_id,
                    counterparty=fields.get("vendor_name"),
                    amount=fields.get("total_amount"),
                    txn_date=fields.get("invoice_date"),
                    invoice_number=fields.get("invoice_number"),
                )
            )

    elif document.doc_type == DocType.CHEQUE:
        results.append(
            validate_cheque_amount_match(
                fields.get("amount_in_words"),
                fields.get("amount_in_figures"),
            )
        )
        results.append(
            validate_cheque_validity(
                fields.get("cheque_date"),
                max_age_months=max_cheque_age_months,
                max_post_dated_days=max_post_dated_days,
                today=today,
            )
        )
        if effective_ocr is not None:
            ocr_res, ocr_score = evaluate_ocr_agreement(fields, effective_ocr)
            results.append(ocr_res)
        if db is not None:
            results.append(
                validate_duplicate(
                    db,
                    document.org_id,
                    counterparty=fields.get("payee_name"),
                    amount=fields.get("amount_in_figures"),
                    txn_date=fields.get("cheque_date"),
                )
            )

    elif document.doc_type in (DocType.BANK_STATEMENT, DocType.EXPENSE_LIST):
        rows = fields.get("rows") or []
        if not rows:
            results.append(make_result("rows_present", False, "No transaction rows extracted"))
        else:
            invalid_dates = [
                idx
                for idx, row in enumerate(rows)
                if not validate_date_valid(
                    row.get("date"), max_age_years=max_date_age_years, today=today
                )["passed"]
            ]
            if invalid_dates:
                results.append(
                    make_result(
                        "date_valid",
                        False,
                        f"Invalid row dates at indices: {invalid_dates}",
                    )
                )
            else:
                results.append(
                    make_result("date_valid", True, f"All {len(rows)} row dates valid")
                )

            if document.doc_type == DocType.BANK_STATEMENT:
                results.append(validate_running_balance(rows))

            if db is not None:
                dup_indices: list[int] = []
                for idx, row in enumerate(rows):
                    amt = row.get("amount")
                    if amt is None:
                        deb = row.get("debit")
                        cred = row.get("credit")
                        amt = deb if deb not in (None, "", 0, "0", "0.00") else cred
                    dup_res = validate_duplicate(
                        db,
                        document.org_id,
                        counterparty=row.get("counterparty"),
                        description=row.get("description"),
                        amount=amt,
                        txn_date=row.get("date"),
                    )
                    if not dup_res["passed"]:
                        dup_indices.append(idx)
                if dup_indices:
                    results.append(
                        make_result(
                            "duplicate",
                            False,
                            f"Duplicate posted row(s) at indices: {dup_indices}",
                        )
                    )
                else:
                    results.append(
                        make_result("duplicate", True, "No duplicate posted rows found")
                    )

    else:
        results.append(
            make_result("doc_type", False, f"Unsupported or unknown doc_type: {document.doc_type.value}")
        )

    return results, ocr_score


def validate_and_score_extraction(
    document: Document,
    extraction: Extraction,
    *,
    db: Session | None = None,
    ocr_result: OCRResult | None = None,
    weights: ConfidenceWeights | None = None,
    today: date | None = None,
) -> tuple[list[ValidationResult], Decimal]:
    """Run validators + confidence scoring, update extraction fields, and log agent_event."""
    if ocr_result is not None:
        extraction.ocr_text = ocr_result.full_text
        extraction.ocr_json = ocr_result.to_json()

    results, ocr_score = run_validators_for_extraction(
        document,
        extraction,
        db=db,
        ocr_text=extraction.ocr_text,
        today=today,
    )

    uncertain = list(extraction.uncertain_fields or [])
    overall = compute_overall_confidence(
        classifier_confidence=document.doc_type_confidence,
        validation_results=results,
        ocr_agreement_score=ocr_score,
        uncertain_fields=uncertain,
        weights=weights,
    )

    extraction.validation_results = list(results)
    extraction.overall_confidence = overall

    if not should_auto_post(overall, results):
        document.status = DocStatus.NEEDS_REVIEW

    if db is not None:
        all_passed = all(r["passed"] for r in results) if results else False
        db.add(
            AgentEvent(
                document_id=document.id,
                node="validate",
                status="ok" if all_passed else "error",
                input_summary={"extraction_id": str(extraction.id), "doc_type": document.doc_type.value},
                output_summary={
                    "overall_confidence": str(overall),
                    "passed": sum(1 for r in results if r["passed"]),
                    "total_checks": len(results),
                    "checks": results,
                },
            )
        )
        db.flush()

    return results, overall
