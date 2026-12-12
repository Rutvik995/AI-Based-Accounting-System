from __future__ import annotations

import time
import uuid
from dataclasses import dataclass, field
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any, TypedDict

from langchain_core.runnables import RunnableConfig
from langgraph.graph import END, START, StateGraph
from pydantic import BaseModel
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.agents.classifier import classify_document
from app.agents.extractor import _next_extraction_version, extract_document
from app.agents.mapper import (
    _extract_amount_and_tax,
    _extract_counterparty_and_description,
    map_extraction_to_entry,
    map_rows_to_entries,
)
from app.core.config import settings
from app.db.session import SessionLocal
from app.models.entities import AgentEvent, Document, Extraction
from app.models.enums import DocStatus, DocType, TxnDirection, TxnStatus
from app.services.confidence import ConfidenceWeights, compute_overall_confidence
from app.services.embeddings import EmbeddingService, get_embedding_service
from app.services.ledger import post_transaction
from app.services.llm import GroqLLMService
from app.services.ocr import OCRProvider, RapidOCRProvider
from app.services.preprocess import preprocess_document
from app.services.tabular import (
    TABULAR_EXTENSIONS,
    infer_column_mapping,
    parse_tabular_rows,
    read_tabular_dataframe,
)
from app.validators.runner import run_validators_for_extraction
from app.validators.types import parse_date_value


class PipelineState(TypedDict):
    document_id: str
    org_id: str
    page_paths: list[str]
    doc_type: str
    doc_type_confidence: float
    extraction: dict[str, Any]
    ocr: dict[str, Any]
    validation: list[dict[str, Any]]
    mapping: dict[str, Any]
    overall_confidence: float
    decision: str
    errors: list[str]


class PipelineConfig(BaseModel):
    use_ocr_crosscheck: bool = True
    use_validators: bool = True
    use_memory: bool = True
    use_confidence_gate: bool = True
    cheque_direction: TxnDirection | None = None


@dataclass
class _RuntimeDeps:
    db: Session
    llm: GroqLLMService
    ocr_provider: OCRProvider
    embedder: EmbeddingService
    config: PipelineConfig
    today: date | None = None
    ocr_page_paths: list[str] = field(default_factory=list)
    is_tabular: bool = False
    cheque_direction: TxnDirection | None = None
    cheque_force_review: bool = False


def _get_runtime(config: RunnableConfig | None) -> _RuntimeDeps:
    configurable = (config or {}).get("configurable", {})
    return configurable["runtime"]


def _elapsed_ms(start: float) -> int:
    return int((time.perf_counter() - start) * 1000)


def _enum_str(value: Any) -> str:
    return value.value if hasattr(value, "value") else str(value)


def _load_document(db: Session, state: PipelineState) -> Document | None:
    try:
        doc_uuid = uuid.UUID(state["document_id"])
    except ValueError:
        return None
    return db.scalar(select(Document).where(Document.id == doc_uuid))


def _load_extraction(db: Session, state: PipelineState) -> Extraction | None:
    ext_id = state.get("extraction", {}).get("extraction_id")
    if not ext_id:
        return None
    return db.scalar(select(Extraction).where(Extraction.id == uuid.UUID(str(ext_id))))


def _record_node_event(
    db: Session,
    *,
    document_id: uuid.UUID | None,
    node: str,
    status: str,
    input_summary: dict[str, Any] | None = None,
    output_summary: dict[str, Any] | None = None,
    tokens_in: int | None = None,
    tokens_out: int | None = None,
    duration_ms: int | None = None,
    error: str | None = None,
) -> None:
    db.add(
        AgentEvent(
            document_id=document_id,
            node=node,
            status=status,
            input_summary=input_summary,
            output_summary=output_summary,
            tokens_in=tokens_in,
            tokens_out=tokens_out,
            duration_ms=duration_ms,
            error=error,
        )
    )
    db.flush()


def _discover_existing_pages(file_path: Path) -> tuple[list[Path], list[Path]]:
    pages_dir = file_path.parent / "pages"
    if not pages_dir.exists():
        return [], []
    all_jpgs = sorted(pages_dir.glob("page_*.jpg"))
    ocr_pages = [p for p in all_jpgs if p.stem.endswith("_ocr")]
    normal_pages = [p for p in all_jpgs if not p.stem.endswith("_ocr")]
    return normal_pages, ocr_pages


def _intake_check_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    if doc is None:
        err = f"Document {state['document_id']} not found"
        _record_node_event(
            rt.db,
            document_id=None,
            node="intake_check",
            status="error",
            input_summary={"document_id": state["document_id"]},
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err], "decision": "needs_review"}

    try:
        doc.status = DocStatus.PROCESSING
        if rt.config.cheque_direction is not None:
            rt.cheque_direction = rt.config.cheque_direction
        else:
            upload_meta = rt.db.scalar(
                select(AgentEvent)
                .where(
                    AgentEvent.document_id == doc.id,
                    AgentEvent.node == "upload_metadata",
                )
                .order_by(AgentEvent.id.desc())
            )
            if upload_meta and upload_meta.input_summary:
                raw_cd = upload_meta.input_summary.get("cheque_direction")
                if raw_cd in ("sent", "received"):
                    rt.cheque_direction = TxnDirection(raw_cd)

        src_path = Path(doc.file_path)
        if src_path.suffix.lower() in TABULAR_EXTENSIONS:
            rt.is_tabular = True
            page_strs = [str(src_path)]
            _record_node_event(
                rt.db,
                document_id=doc.id,
                node="intake_check",
                status="ok",
                input_summary={"file_path": doc.file_path},
                output_summary={"tabular": True, "page_count": 1},
                duration_ms=_elapsed_ms(start),
            )
            return {
                "org_id": str(doc.org_id),
                "page_paths": page_strs,
            }

        pages, ocr_pages = _discover_existing_pages(src_path)
        if not pages:
            prep = preprocess_document(
                src_path,
                output_dir=src_path.parent / "pages",
                include_ocr_variant=rt.config.use_ocr_crosscheck,
            )
            pages = prep.page_paths
            ocr_pages = prep.ocr_page_paths
            doc.page_count = prep.page_count

        rt.ocr_page_paths = [str(p) for p in ocr_pages]
        page_strs = [str(p) for p in pages]
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="intake_check",
            status="ok",
            input_summary={"file_path": doc.file_path},
            output_summary={"page_count": len(page_strs), "ocr_pages": len(ocr_pages)},
            duration_ms=_elapsed_ms(start),
        )
        return {
            "org_id": str(doc.org_id),
            "page_paths": page_strs,
        }
    except Exception as exc:
        err = f"intake_check failed: {exc}"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="intake_check",
            status="error",
            input_summary={"file_path": doc.file_path},
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err], "decision": "needs_review"}


def _classify_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    assert doc is not None
    page_paths = [Path(p) for p in state["page_paths"]]

    try:
        outcome = classify_document(rt.db, doc, page_paths, llm=rt.llm)
        doc_type_str = _enum_str(doc.doc_type)
        conf_val = float(doc.doc_type_confidence or 0.0)
        errors = list(state["errors"])
        if outcome.error:
            errors.append(f"classify failed: {outcome.error}")
        return {
            "doc_type": doc_type_str,
            "doc_type_confidence": conf_val,
            "errors": errors,
        }
    except Exception as exc:
        err = f"classify failed: {exc}"
        doc.doc_type = DocType.UNKNOWN
        doc.doc_type_confidence = Decimal("0.000")
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="classify",
            status="error",
            input_summary={"page_count": len(page_paths)},
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {
            "doc_type": DocType.UNKNOWN.value,
            "doc_type_confidence": 0.0,
            "errors": [*state["errors"], err],
        }


def _route_after_intake(state: PipelineState) -> str:
    if state.get("errors") or not state.get("page_paths"):
        return "needs_review"
    first = Path(state["page_paths"][0])
    if first.suffix.lower() in TABULAR_EXTENSIONS:
        return "extract"
    return "classify"


def _route_after_classify(state: PipelineState) -> str:
    if state.get("errors") or state.get("doc_type", "unknown") == DocType.UNKNOWN.value:
        return "needs_review"
    return "extract"


def _extract_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    assert doc is not None
    page_paths = [Path(p) for p in state["page_paths"]]

    try:
        if page_paths and page_paths[0].suffix.lower() in TABULAR_EXTENSIONS:
            df = read_tabular_dataframe(page_paths[0])
            col_map, t_in, t_out, lat_ms, model_used = infer_column_mapping(
                df, doc.sha256, llm=rt.llm
            )
            inferred_type, parsed_fields = parse_tabular_rows(df, col_map)
            doc.doc_type = inferred_type
            doc.doc_type_confidence = Decimal("0.950")
            next_ver = _next_extraction_version(rt.db, doc.id)
            extraction = Extraction(
                document_id=doc.id,
                version=next_ver,
                fields=parsed_fields,
                raw_llm_output=col_map.model_dump(mode="json"),
                uncertain_fields=list(col_map.uncertain_fields),
                model_name=model_used,
                prompt_version="map_columns_v1",
                tokens_in=t_in,
                tokens_out=t_out,
                latency_ms=lat_ms,
            )
            rt.db.add(extraction)
            rt.db.flush()
            _record_node_event(
                rt.db,
                document_id=doc.id,
                node="extract",
                status="ok",
                input_summary={"tabular": True, "columns": list(df.columns)},
                output_summary={
                    "doc_type": inferred_type.value,
                    "rows": len(parsed_fields.get("rows", [])),
                },
                tokens_in=t_in,
                tokens_out=t_out,
                duration_ms=lat_ms,
            )
            return {
                "doc_type": inferred_type.value,
                "doc_type_confidence": 0.95,
                "extraction": {
                    "extraction_id": str(extraction.id),
                    "version": extraction.version,
                    "fields": dict(extraction.fields or {}),
                    "uncertain_fields": list(extraction.uncertain_fields or []),
                    "model_name": extraction.model_name,
                    "prompt_version": extraction.prompt_version,
                    "tokens_in": t_in,
                    "tokens_out": t_out,
                    "latency_ms": lat_ms,
                },
            }

        extraction = extract_document(
            rt.db,
            doc,
            page_paths,
            doc_type=DocType(state["doc_type"]),
            llm=rt.llm,
        )
        uncertain = list(extraction.uncertain_fields or [])
        errors = list(state["errors"])
        if "__validation_failed__" in uncertain:
            errors.append("extract failed schema validation after retries")
        return {
            "extraction": {
                "extraction_id": str(extraction.id),
                "version": extraction.version,
                "fields": dict(extraction.fields or {}),
                "uncertain_fields": uncertain,
                "model_name": extraction.model_name,
                "prompt_version": extraction.prompt_version,
                "tokens_in": extraction.tokens_in or 0,
                "tokens_out": extraction.tokens_out or 0,
                "latency_ms": extraction.latency_ms or 0,
            },
            "errors": errors,
        }
    except Exception as exc:
        err = f"extract failed: {exc}"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="extract",
            status="error",
            input_summary={"doc_type": state["doc_type"]},
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err]}


def _route_after_extract(state: PipelineState) -> str:
    if state.get("errors") or not state.get("extraction", {}).get("fields"):
        return "needs_review"
    return "ocr_crosscheck"


def _ocr_crosscheck_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    assert doc is not None
    extraction = _load_extraction(rt.db, state)

    if not rt.config.use_ocr_crosscheck or rt.is_tabular:
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="ocr_crosscheck",
            status="skipped",
            output_summary={
                "reason": "tabular upload" if rt.is_tabular else "disabled by config"
            },
            duration_ms=_elapsed_ms(start),
        )
        return {"ocr": {"skipped": True, "ocr_text": None, "ocr_json": None}}

    try:
        ocr_inputs = [Path(p) for p in (rt.ocr_page_paths or state["page_paths"])]
        ocr_res = rt.ocr_provider.extract_pages(ocr_inputs)
        ocr_text = ocr_res.full_text
        ocr_json = ocr_res.to_json()
        if extraction is not None:
            extraction.ocr_text = ocr_text
            extraction.ocr_json = ocr_json
            rt.db.flush()

        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="ocr_crosscheck",
            status="ok",
            input_summary={"pages": len(ocr_inputs)},
            output_summary={"line_count": len(ocr_res.lines)},
            duration_ms=_elapsed_ms(start),
        )
        return {
            "ocr": {
                "skipped": False,
                "ocr_text": ocr_text,
                "ocr_json": ocr_json,
                "line_count": len(ocr_res.lines),
            }
        }
    except Exception as exc:
        err = f"ocr_crosscheck failed: {exc}"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="ocr_crosscheck",
            status="error",
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err]}


def _route_after_ocr(state: PipelineState) -> str:
    if state.get("errors"):
        return "needs_review"
    return "validate"


def _validate_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    assert doc is not None
    extraction = _load_extraction(rt.db, state)

    if not rt.config.use_validators or extraction is None:
        fallback_conf = float(state.get("doc_type_confidence", 0.0))
        if extraction is not None:
            extraction.validation_results = []
            extraction.overall_confidence = Decimal(f"{fallback_conf:.3f}")
            rt.db.flush()
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="validate",
            status="skipped",
            output_summary={"reason": "disabled by config"},
            duration_ms=_elapsed_ms(start),
        )
        return {"validation": [], "overall_confidence": fallback_conf}

    try:
        ocr_text = state.get("ocr", {}).get("ocr_text")
        results, ocr_score = run_validators_for_extraction(
            doc,
            extraction,
            db=rt.db,
            ocr_text=ocr_text,
            today=rt.today,
        )
        uncertain = list(extraction.uncertain_fields or [])
        weights = (
            None
            if (rt.config.use_ocr_crosscheck and not rt.is_tabular)
            else ConfidenceWeights(classifier=0.20, validators=0.60, ocr_agreement=0.0, certainty=0.20)
        )
        overall = compute_overall_confidence(
            classifier_confidence=doc.doc_type_confidence,
            validation_results=results,
            ocr_agreement_score=ocr_score,
            uncertain_fields=uncertain,
            weights=weights,
        )
        extraction.validation_results = [dict(r) for r in results]
        extraction.overall_confidence = overall
        rt.db.flush()

        # Cheque strict guard: words/figures mismatch, uncertain payee/amount, or unknown direction -> ALWAYS needs_review
        if doc.doc_type == DocType.CHEQUE:
            fields = dict(extraction.fields or {})
            uncertain_set = {str(f).strip().lower() for f in uncertain}
            amt_match_ok = all(
                r["passed"] for r in results if r["check"] == "cheque_amount_match"
            )
            payee_missing = not str(fields.get("payee_name") or "").strip()
            amount_missing = fields.get("amount_in_figures") is None
            payee_uncertain = "payee_name" in uncertain_set or "payee" in uncertain_set
            amt_uncertain = bool(
                uncertain_set & {"amount_in_figures", "amount_in_words", "amount"}
            )
            direction_missing = rt.cheque_direction is None
            if (
                not amt_match_ok
                or payee_missing
                or amount_missing
                or payee_uncertain
                or amt_uncertain
                or direction_missing
            ):
                rt.cheque_force_review = True

        all_passed = bool(results) and all(r["passed"] for r in results)
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="validate",
            status="ok" if all_passed else "error",
            input_summary={"extraction_id": str(extraction.id)},
            output_summary={
                "overall_confidence": str(overall),
                "passed": sum(1 for r in results if r["passed"]),
                "total_checks": len(results),
            },
            duration_ms=_elapsed_ms(start),
        )
        return {
            "validation": [dict(r) for r in results],
            "overall_confidence": float(overall),
        }
    except Exception as exc:
        err = f"validate failed: {exc}"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="validate",
            status="error",
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err], "overall_confidence": 0.0}


def _route_after_validate(state: PipelineState) -> str:
    if state.get("errors"):
        return "needs_review"
    return "map"


def _map_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    assert doc is not None
    extraction = _load_extraction(rt.db, state)
    if extraction is None:
        err = "map failed: missing extraction"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="map",
            status="error",
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err]}

    try:
        k = 5 if rt.config.use_memory else 0
        if doc.doc_type in (DocType.BANK_STATEMENT, DocType.EXPENSE_LIST):
            mapped_rows = map_rows_to_entries(
                rt.db,
                doc,
                extraction,
                llm=rt.llm,
                embedder=rt.embedder,
                k=k,
            )
            return {
                "mapping": {
                    "multi_row": True,
                    "rows": mapped_rows,
                    "needs_review": True,
                }
            }

        mapping_res = map_extraction_to_entry(
            rt.db,
            doc,
            extraction,
            llm=rt.llm,
            embedder=rt.embedder,
            k=k,
            direction_override=rt.cheque_direction if doc.doc_type == DocType.CHEQUE else None,
        )
        mapping_dict = mapping_res.model_dump(mode="json")
        errors = list(state["errors"])
        if mapping_res.needs_review:
            errors.append(mapping_res.reason)
        return {"mapping": mapping_dict, "errors": errors}
    except Exception as exc:
        err = f"map failed: {exc}"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="map",
            status="error",
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        return {"errors": [*state["errors"], err]}


def _confidence_gate_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    doc_id = doc.id if doc is not None else None

    errors = state.get("errors", [])
    doc_type = state.get("doc_type", DocType.UNKNOWN.value)
    validation = state.get("validation", [])
    mapping = state.get("mapping", {})
    overall_conf = float(state.get("overall_confidence", 0.0))

    has_mapping_lines = bool(mapping.get("lines")) and not bool(mapping.get("needs_review"))

    if mapping.get("multi_row"):
        decision = "needs_review"
    elif doc_type == DocType.CHEQUE.value and rt.cheque_force_review:
        decision = "needs_review"
    elif errors or doc_type == DocType.UNKNOWN.value or not has_mapping_lines:
        decision = "needs_review"
    elif not rt.config.use_confidence_gate:
        decision = "auto_post"
    else:
        validators_ok = (
            all(bool(item.get("passed")) for item in validation)
            if rt.config.use_validators and validation
            else (not rt.config.use_validators)
        )
        if validators_ok and overall_conf >= settings.AUTO_POST_THRESHOLD:
            decision = "auto_post"
        else:
            decision = "needs_review"

    _record_node_event(
        rt.db,
        document_id=doc_id,
        node="confidence_gate",
        status="ok",
        input_summary={
            "doc_type": doc_type,
            "overall_confidence": overall_conf,
            "threshold": settings.AUTO_POST_THRESHOLD,
            "validators_count": len(validation),
            "errors_count": len(errors),
        },
        output_summary={"decision": decision},
        duration_ms=_elapsed_ms(start),
    )
    return {"decision": decision}


def _route_after_gate(state: PipelineState) -> str:
    return "auto_post" if state.get("decision") == "auto_post" else "needs_review"


def _build_txn_payload(
    state: PipelineState,
    *,
    status: TxnStatus,
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    fields = dict(state.get("extraction", {}).get("fields", {}))
    mapping = dict(state.get("mapping", {}))
    amount, _ = _extract_amount_and_tax(fields)
    counterparty, description = _extract_counterparty_and_description(fields)

    raw_date = (
        fields.get("invoice_date")
        or fields.get("cheque_date")
        or (fields.get("rows")[0].get("date") if fields.get("rows") else None)
    )
    txn_date = parse_date_value(raw_date) or date.today()

    ext_id = state.get("extraction", {}).get("extraction_id")
    txn_data = {
        "document_id": uuid.UUID(state["document_id"]),
        "extraction_id": uuid.UUID(str(ext_id)) if ext_id else None,
        "txn_date": txn_date,
        "description": description or mapping.get("reason"),
        "counterparty": counterparty,
        "direction": TxnDirection(mapping["direction"]),
        "amount": amount,
        "currency": str(fields.get("currency") or "INR"),
        "category": mapping.get("category"),
        "status": status,
        "source": "auto",
        "confidence": Decimal(f"{float(state.get('overall_confidence', 0.0)):.3f}"),
        "memo": mapping.get("reason"),
    }
    lines = [
        {
            "account_id": uuid.UUID(str(ln["account_id"])),
            "debit": Decimal(str(ln["debit"])),
            "credit": Decimal(str(ln["credit"])),
        }
        for ln in mapping.get("lines", [])
    ]
    return txn_data, lines


def _auto_post_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    assert doc is not None

    try:
        txn_data, lines = _build_txn_payload(state, status=TxnStatus.POSTED)
        txn = post_transaction(doc.org_id, txn_data, lines, db=rt.db)
        doc.status = DocStatus.APPROVED
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="auto_post",
            status="ok",
            output_summary={"transaction_id": str(txn.id), "amount": str(txn.amount)},
            duration_ms=_elapsed_ms(start),
        )
        return {"decision": "auto_post"}
    except Exception as exc:
        err = f"auto_post failed: {exc}"
        _record_node_event(
            rt.db,
            document_id=doc.id,
            node="auto_post",
            status="error",
            duration_ms=_elapsed_ms(start),
            error=err,
        )
        # Fallback safely to needs_review without crashing
        doc.status = DocStatus.NEEDS_REVIEW
        rt.db.flush()
        return {"decision": "needs_review", "errors": [*state["errors"], err]}


def _needs_review_node(state: PipelineState, config: RunnableConfig) -> dict[str, Any]:
    start = time.perf_counter()
    rt = _get_runtime(config)
    doc = _load_document(rt.db, state)
    if doc is None:
        _record_node_event(
            rt.db,
            document_id=None,
            node="needs_review",
            status="ok",
            output_summary={"errors": state.get("errors", [])},
            duration_ms=_elapsed_ms(start),
        )
        return {"decision": "needs_review"}

    doc.status = DocStatus.NEEDS_REVIEW
    draft_txn_id: str | None = None
    draft_txn_ids: list[str] = []
    errors = list(state.get("errors", []))
    mapping = state.get("mapping", {})
    ext_id = state.get("extraction", {}).get("extraction_id")
    fields = dict(state.get("extraction", {}).get("fields", {}))

    if mapping.get("multi_row"):
        for row_item in mapping.get("rows", []):
            try:
                row_idx = int(row_item.get("row_index", 0))
                row_amt = Decimal(str(row_item.get("amount", "0")))
                if row_amt <= Decimal("0") or len(row_item.get("lines", [])) < 2:
                    continue
                row_date = parse_date_value(row_item.get("date")) or date.today()
                row_memo = f"row:{row_idx} | {row_item.get('reason') or row_item.get('description') or ''}".strip()
                row_txn = post_transaction(
                    doc.org_id,
                    {
                        "document_id": doc.id,
                        "extraction_id": uuid.UUID(str(ext_id)) if ext_id else None,
                        "txn_date": row_date,
                        "description": row_item.get("description"),
                        "counterparty": row_item.get("counterparty") or fields.get("account_holder"),
                        "direction": TxnDirection(row_item["direction"]),
                        "amount": row_amt,
                        "currency": str(fields.get("currency") or "INR"),
                        "category": row_item.get("category"),
                        "status": TxnStatus.DRAFT,
                        "source": "auto",
                        "confidence": Decimal(f"{float(state.get('overall_confidence', 0.0)):.3f}"),
                        "memo": row_memo,
                    },
                    [
                        {
                            "account_id": uuid.UUID(str(ln["account_id"])),
                            "debit": Decimal(str(ln["debit"])),
                            "credit": Decimal(str(ln["credit"])),
                        }
                        for ln in row_item.get("lines", [])
                    ],
                    db=rt.db,
                )
                draft_txn_ids.append(str(row_txn.id))
            except Exception as exc:
                errors.append(f"row {row_item.get('row_index')} draft save skipped: {exc}")
    elif mapping.get("lines") and not mapping.get("needs_review"):
        try:
            txn_data, lines = _build_txn_payload(state, status=TxnStatus.DRAFT)
            if txn_data["amount"] > Decimal("0") and len(lines) >= 2:
                draft_txn = post_transaction(doc.org_id, txn_data, lines, db=rt.db)
                draft_txn_id = str(draft_txn.id)
        except Exception as exc:
            errors.append(f"draft transaction save skipped: {exc}")

    _record_node_event(
        rt.db,
        document_id=doc.id,
        node="needs_review",
        status="ok",
        output_summary={
            "draft_transaction_id": draft_txn_id,
            "draft_transaction_ids": draft_txn_ids,
            "errors": errors,
        },
        duration_ms=_elapsed_ms(start),
    )
    return {"decision": "needs_review", "errors": errors}


def build_pipeline_graph():
    """Compile the LangGraph document processing state machine."""
    graph = StateGraph(PipelineState)
    graph.add_node("intake_check", _intake_check_node)
    graph.add_node("classify", _classify_node)
    graph.add_node("extract", _extract_node)
    graph.add_node("ocr_crosscheck", _ocr_crosscheck_node)
    graph.add_node("validate", _validate_node)
    graph.add_node("map", _map_node)
    graph.add_node("confidence_gate", _confidence_gate_node)
    graph.add_node("auto_post", _auto_post_node)
    graph.add_node("needs_review", _needs_review_node)

    graph.add_edge(START, "intake_check")
    graph.add_conditional_edges(
        "intake_check",
        _route_after_intake,
        {"classify": "classify", "extract": "extract", "needs_review": "needs_review"},
    )
    graph.add_conditional_edges(
        "classify",
        _route_after_classify,
        {"extract": "extract", "needs_review": "needs_review"},
    )
    graph.add_conditional_edges(
        "extract",
        _route_after_extract,
        {"ocr_crosscheck": "ocr_crosscheck", "needs_review": "needs_review"},
    )
    graph.add_conditional_edges(
        "ocr_crosscheck",
        _route_after_ocr,
        {"validate": "validate", "needs_review": "needs_review"},
    )
    graph.add_conditional_edges(
        "validate",
        _route_after_validate,
        {"map": "map", "needs_review": "needs_review"},
    )
    graph.add_edge("map", "confidence_gate")
    graph.add_conditional_edges(
        "confidence_gate",
        _route_after_gate,
        {"auto_post": "auto_post", "needs_review": "needs_review"},
    )
    graph.add_edge("auto_post", END)
    graph.add_edge("needs_review", END)

    return graph.compile()


PIPELINE_GRAPH = build_pipeline_graph()


def run_pipeline(
    document_id: uuid.UUID | str,
    config: dict[str, Any] | PipelineConfig | None = None,
    *,
    db: Session | None = None,
    llm: GroqLLMService | None = None,
    ocr_provider: OCRProvider | None = None,
    embedder: EmbeddingService | None = None,
    today: date | None = None,
) -> PipelineState:
    """Run the full LangGraph accounting pipeline for a stored document."""
    pipeline_cfg = (
        config
        if isinstance(config, PipelineConfig)
        else PipelineConfig(**(config or {}))
    )
    initial_state: PipelineState = {
        "document_id": str(document_id),
        "org_id": "",
        "page_paths": [],
        "doc_type": DocType.UNKNOWN.value,
        "doc_type_confidence": 0.0,
        "extraction": {},
        "ocr": {},
        "validation": [],
        "mapping": {},
        "overall_confidence": 0.0,
        "decision": "needs_review",
        "errors": [],
    }

    def _invoke(session: Session) -> PipelineState:
        runtime = _RuntimeDeps(
            db=session,
            llm=llm or GroqLLMService(),
            ocr_provider=ocr_provider or RapidOCRProvider(),
            embedder=embedder or get_embedding_service(),
            config=pipeline_cfg,
            today=today,
        )
        return PIPELINE_GRAPH.invoke(
            initial_state,
            config={"configurable": {"runtime": runtime}},
        )

    if db is not None:
        if db.in_transaction():
            return _invoke(db)
        with db.begin():
            return _invoke(db)

    with SessionLocal() as session:
        with session.begin():
            return _invoke(session)
