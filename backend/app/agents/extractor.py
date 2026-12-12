from __future__ import annotations

import json
from collections.abc import Sequence
from decimal import Decimal
from pathlib import Path
from typing import Any

from pydantic import BaseModel
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.agents.classifier import ClassificationOutcome, classify_document
from app.models.entities import AgentEvent, Document, Extraction
from app.models.enums import DocStatus, DocType
from app.prompts import load_prompt
from app.schemas.extraction import (
    BankStatement,
    Cheque,
    ExpenseList,
    InvoiceOrReceipt,
)
from app.services.llm import GroqLLMService, LLMResult, LLMValidationError
from app.services.preprocess import batch_pages_for_llm

SCHEMA_BY_DOC_TYPE: dict[DocType, tuple[str, type[BaseModel]]] = {
    DocType.INVOICE: ("extract_invoice_v1", InvoiceOrReceipt),
    DocType.RECEIPT: ("extract_invoice_v1", InvoiceOrReceipt),
    DocType.CHEQUE: ("extract_cheque_v1", Cheque),
    DocType.BANK_STATEMENT: ("extract_bank_statement_v1", BankStatement),
    DocType.EXPENSE_LIST: ("extract_expense_list_v1", ExpenseList),
}


def _next_extraction_version(db: Session, document_id: Any) -> int:
    current_max = db.scalar(
        select(func.max(Extraction.version)).where(Extraction.document_id == document_id)
    )
    return int(current_max or 0) + 1


def _to_json_safe(data: Any) -> Any:
    return json.loads(json.dumps(data, default=str))


def _merge_page_models(
    schema_cls: type[BaseModel], models: list[BaseModel]
) -> dict[str, Any]:
    """Merge multi-page extraction outputs into one normalized dict."""
    if len(models) == 1:
        return models[0].model_dump(mode="json")

    merged_uncertain: list[str] = []
    seen_uncertain: set[str] = set()
    for m in models:
        for field in getattr(m, "uncertain_fields", []) or []:
            if field not in seen_uncertain:
                seen_uncertain.add(field)
                merged_uncertain.append(field)

    if schema_cls in (BankStatement, ExpenseList):
        combined_rows: list[dict[str, Any]] = []
        base_dump = models[0].model_dump(mode="json")
        for m in models:
            dumped = m.model_dump(mode="json")
            combined_rows.extend(dumped.get("rows", []))
            for k in ("account_holder", "period_start", "period_end"):
                if k in base_dump and base_dump[k] is None and dumped.get(k) is not None:
                    base_dump[k] = dumped[k]
        base_dump["rows"] = combined_rows
        base_dump["uncertain_fields"] = merged_uncertain
        return base_dump

    if schema_cls is InvoiceOrReceipt:
        base_dump = models[0].model_dump(mode="json")
        combined_items: list[dict[str, Any]] = []
        for m in models:
            dumped = m.model_dump(mode="json")
            combined_items.extend(dumped.get("line_items", []))
            for k, val in dumped.items():
                if k in ("line_items", "uncertain_fields"):
                    continue
                if base_dump.get(k) is None and val is not None:
                    base_dump[k] = val
        base_dump["line_items"] = combined_items
        base_dump["uncertain_fields"] = merged_uncertain
        return base_dump

    base_dump = models[0].model_dump(mode="json")
    for m in models[1:]:
        for k, val in m.model_dump(mode="json").items():
            if k == "uncertain_fields":
                continue
            if base_dump.get(k) is None and val is not None:
                base_dump[k] = val
    base_dump["uncertain_fields"] = merged_uncertain
    return base_dump


def extract_document(
    db: Session,
    document: Document,
    page_paths: Sequence[Path],
    *,
    doc_type: DocType | None = None,
    llm: GroqLLMService | None = None,
    ocr_text: str | None = None,
    ocr_json: Any | None = None,
) -> Extraction:
    """Extract structured fields according to document type and store in extractions."""
    target_type = doc_type or document.doc_type
    next_version = _next_extraction_version(db, document.id)

    if target_type == DocType.UNKNOWN or target_type not in SCHEMA_BY_DOC_TYPE:
        document.status = DocStatus.NEEDS_REVIEW
        extraction = Extraction(
            document_id=document.id,
            version=next_version,
            fields={},
            ocr_text=ocr_text,
            ocr_json=ocr_json,
            uncertain_fields=["doc_type"],
            overall_confidence=Decimal("0.000"),
            prompt_version="skipped_unknown",
        )
        db.add(extraction)
        db.add(
            AgentEvent(
                document_id=document.id,
                node="extract",
                status="skipped",
                input_summary={"doc_type": target_type.value},
                output_summary={"reason": "unknown document type"},
            )
        )
        db.flush()
        return extraction

    service = llm or GroqLLMService()
    prompt_name, schema_cls = SCHEMA_BY_DOC_TYPE[target_type]
    prompt_text, prompt_version = load_prompt(prompt_name)
    batches = batch_pages_for_llm(page_paths)
    if not batches:
        raise ValueError("At least one page image path is required for extraction")

    input_summary = {
        "document_id": str(document.id),
        "doc_type": target_type.value,
        "schema": schema_cls.__name__,
        "batches": len(batches),
        "total_pages": len(page_paths),
    }

    batch_results: list[LLMResult[BaseModel]] = []
    total_tokens_in = 0
    total_tokens_out = 0
    total_latency_ms = 0
    total_retries = 0

    try:
        for idx, batch in enumerate(batches, start=1):
            batch_prompt_version = (
                prompt_version if len(batches) == 1 else f"{prompt_version}#page_{idx}"
            )
            res = service.call_json(
                prompt=prompt_text,
                prompt_version=batch_prompt_version,
                schema=schema_cls,
                file_sha256=document.sha256,
                image_paths=batch,
            )
            batch_results.append(res)
            total_tokens_in += res.tokens_in
            total_tokens_out += res.tokens_out
            total_latency_ms += res.latency_ms
            total_retries += res.retries

        parsed_models = [res.parsed for res in batch_results]
        merged_fields = _merge_page_models(schema_cls, parsed_models)
        raw_payload: Any = (
            _to_json_safe(batch_results[0].raw_json)
            if len(batch_results) == 1
            else [_to_json_safe(r.raw_json) for r in batch_results]
        )
        uncertain = list(merged_fields.get("uncertain_fields", []))
        if uncertain:
            document.status = DocStatus.NEEDS_REVIEW

        extraction = Extraction(
            document_id=document.id,
            version=next_version,
            fields=merged_fields,
            raw_llm_output=raw_payload,
            ocr_text=ocr_text,
            ocr_json=ocr_json,
            uncertain_fields=uncertain,
            overall_confidence=document.doc_type_confidence,
            model_name=batch_results[0].model_name,
            prompt_version=prompt_version,
            tokens_in=total_tokens_in,
            tokens_out=total_tokens_out,
            latency_ms=total_latency_ms,
        )
        db.add(extraction)
        db.add(
            AgentEvent(
                document_id=document.id,
                node="extract",
                status="retry" if total_retries > 0 else "ok",
                input_summary=input_summary,
                output_summary={
                    "extraction_version": next_version,
                    "uncertain_fields": uncertain,
                    "retries": total_retries,
                },
                tokens_in=total_tokens_in,
                tokens_out=total_tokens_out,
                duration_ms=total_latency_ms,
            )
        )
        db.flush()
        return extraction

    except LLMValidationError as exc:
        document.status = DocStatus.NEEDS_REVIEW
        extraction = Extraction(
            document_id=document.id,
            version=next_version,
            fields={},
            raw_llm_output={"raw_outputs": exc.raw_outputs},
            ocr_text=ocr_text,
            ocr_json=ocr_json,
            uncertain_fields=["__validation_failed__"],
            overall_confidence=Decimal("0.000"),
            prompt_version=prompt_version,
            tokens_in=total_tokens_in + exc.tokens_in,
            tokens_out=total_tokens_out + exc.tokens_out,
            latency_ms=total_latency_ms + exc.latency_ms,
        )
        db.add(extraction)
        db.add(
            AgentEvent(
                document_id=document.id,
                node="extract",
                status="error",
                input_summary=input_summary,
                output_summary={"extraction_version": next_version, "retries": exc.retries},
                tokens_in=total_tokens_in + exc.tokens_in,
                tokens_out=total_tokens_out + exc.tokens_out,
                duration_ms=total_latency_ms + exc.latency_ms,
                error=str(exc),
            )
        )
        db.flush()
        return extraction


def classify_and_extract(
    db: Session,
    document: Document,
    page_paths: Sequence[Path],
    *,
    llm: GroqLLMService | None = None,
    ocr_text: str | None = None,
    ocr_json: Any | None = None,
) -> tuple[ClassificationOutcome, Extraction]:
    """Classify a document and then extract its fields into the extractions table."""
    service = llm or GroqLLMService()
    cls_outcome = classify_document(db, document, page_paths, llm=service)
    extraction = extract_document(
        db,
        document,
        page_paths,
        doc_type=document.doc_type,
        llm=service,
        ocr_text=ocr_text,
        ocr_json=ocr_json,
    )
    return cls_outcome, extraction
