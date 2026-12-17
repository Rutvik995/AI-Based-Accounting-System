from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from sqlalchemy import func, select

from app.agents.graph import run_pipeline
from app.core.config import settings
from app.core.scrubber import scrub_data
from app.db.session import SessionLocal
from app.models.entities import AgentEvent, Document, Extraction, Transaction


def run_db_sanity_check(*, out_path: Path) -> dict[str, Any]:
    """Run existing DB documents end-to-end and save scrubbed per-stage output."""
    results: list[dict[str, Any]] = []
    with SessionLocal() as db:
        docs = db.scalars(select(Document).order_by(Document.created_at.asc())).all()
        doc_ids = [d.id for d in docs]

    for doc_id in doc_ids:
        with SessionLocal() as db:
            max_ev_before = int(
                db.scalar(
                    select(func.coalesce(func.max(AgentEvent.id), 0)).where(
                        AgentEvent.document_id == doc_id
                    )
                )
                or 0
            )
            doc_before = db.get(Document, doc_id)
            fname = doc_before.original_filename if doc_before else str(doc_id)

        state = run_pipeline(doc_id)

        with SessionLocal() as db:
            doc_after = db.get(Document, doc_id)
            new_events = db.scalars(
                select(AgentEvent)
                .where(AgentEvent.document_id == doc_id, AgentEvent.id > max_ev_before)
                .order_by(AgentEvent.id.asc())
            ).all()
            latest_ext = db.scalar(
                select(Extraction)
                .where(Extraction.document_id == doc_id)
                .order_by(Extraction.version.desc())
            )
            latest_txn = db.scalar(
                select(Transaction)
                .where(Transaction.document_id == doc_id)
                .order_by(Transaction.created_at.desc())
            )

            stages = [
                {
                    "node": ev.node,
                    "status": ev.status,
                    "duration_ms": ev.duration_ms,
                    "tokens_in": ev.tokens_in,
                    "tokens_out": ev.tokens_out,
                    "input_summary": ev.input_summary,
                    "output_summary": ev.output_summary,
                    "error": ev.error,
                }
                for ev in new_events
            ]

            def _ev_str(v: Any) -> str | None:
                if v is None:
                    return None
                return str(v.value if hasattr(v, "value") else v)

            results.append(
                {
                    "document_id": str(doc_id),
                    "filename": fname,
                    "doc_type": _ev_str(doc_after.doc_type) if doc_after else None,
                    "doc_type_confidence": str(doc_after.doc_type_confidence) if doc_after else None,
                    "status": _ev_str(doc_after.status) if doc_after else None,
                    "decision": state.get("decision"),
                    "overall_confidence": state.get("overall_confidence"),
                    "errors": state.get("errors", []),
                    "extraction_fields": latest_ext.fields if latest_ext else None,
                    "uncertain_fields": latest_ext.uncertain_fields if latest_ext else None,
                    "ocr_text_preview": (latest_ext.ocr_text or "")[:500] if latest_ext else None,
                    "validation_results": latest_ext.validation_results if latest_ext else None,
                    "transaction": {
                        "id": str(latest_txn.id),
                        "status": _ev_str(latest_txn.status),
                        "direction": _ev_str(latest_txn.direction),
                        "amount": str(latest_txn.amount),
                        "category": latest_txn.category,
                        "counterparty": latest_txn.counterparty,
                    }
                    if latest_txn
                    else None,
                    "stages": stages,
                }
            )

    payload = scrub_data(
        {
            "vision_model": settings.GROQ_VISION_MODEL,
            "text_model": settings.GROQ_TEXT_MODEL,
            "documents": results,
        }
    )
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(payload, indent=2, default=str), encoding="utf-8")
    return payload


if __name__ == "__main__":
    summary = run_db_sanity_check(out_path=Path("diagnostics/out/db_sanity_check.json"))
    print(json.dumps(summary, indent=2, default=str))
