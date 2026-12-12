from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from decimal import Decimal
from pathlib import Path

from sqlalchemy.orm import Session

from app.models.entities import AgentEvent, Document
from app.models.enums import DocStatus, DocType
from app.prompts import load_prompt
from app.schemas.extraction import Classification
from app.services.llm import GroqLLMService, LLMValidationError
from app.services.preprocess import MAX_PAGES_PER_LLM_REQUEST

CLASSIFY_PROMPT_NAME = "classify_v1"


@dataclass(frozen=True)
class ClassificationOutcome:
    classification: Classification | None
    model_name: str | None
    prompt_version: str
    tokens_in: int
    tokens_out: int
    latency_ms: int
    cache_hit: bool
    needs_review: bool
    error: str | None = None


def classify_document(
    db: Session,
    document: Document,
    page_paths: Sequence[Path],
    *,
    llm: GroqLLMService | None = None,
) -> ClassificationOutcome:
    """Classify a document using up to 3 preprocessed page images and trace to agent_events."""
    service = llm or GroqLLMService()
    prompt_text, prompt_version = load_prompt(CLASSIFY_PROMPT_NAME)
    sample_pages = [Path(p) for p in page_paths[:MAX_PAGES_PER_LLM_REQUEST]]
    if not sample_pages:
        raise ValueError("At least one page image path is required for classification")

    input_summary = {
        "document_id": str(document.id),
        "page_count": len(page_paths),
        "pages_sent": len(sample_pages),
        "prompt_version": prompt_version,
    }

    try:
        result = service.call_json(
            prompt=prompt_text,
            prompt_version=prompt_version,
            schema=Classification,
            file_sha256=document.sha256,
            image_paths=sample_pages,
        )
        cls_out = result.parsed
        document.doc_type = cls_out.doc_type
        document.doc_type_confidence = Decimal(str(round(cls_out.confidence, 3)))
        needs_review = cls_out.doc_type == DocType.UNKNOWN
        if needs_review:
            document.status = DocStatus.NEEDS_REVIEW

        event_status = "retry" if result.retries > 0 else "ok"
        db.add(
            AgentEvent(
                document_id=document.id,
                node="classify",
                status=event_status,
                input_summary=input_summary,
                output_summary={
                    "doc_type": cls_out.doc_type.value,
                    "confidence": cls_out.confidence,
                    "reason": cls_out.reason,
                    "cache_hit": result.cache_hit,
                    "retries": result.retries,
                },
                tokens_in=result.tokens_in,
                tokens_out=result.tokens_out,
                duration_ms=result.latency_ms,
            )
        )
        db.flush()

        return ClassificationOutcome(
            classification=cls_out,
            model_name=result.model_name,
            prompt_version=result.prompt_version,
            tokens_in=result.tokens_in,
            tokens_out=result.tokens_out,
            latency_ms=result.latency_ms,
            cache_hit=result.cache_hit,
            needs_review=needs_review,
        )

    except LLMValidationError as exc:
        document.doc_type = DocType.UNKNOWN
        document.doc_type_confidence = Decimal("0.000")
        document.status = DocStatus.NEEDS_REVIEW
        db.add(
            AgentEvent(
                document_id=document.id,
                node="classify",
                status="error",
                input_summary=input_summary,
                output_summary={"retries": exc.retries},
                tokens_in=exc.tokens_in,
                tokens_out=exc.tokens_out,
                duration_ms=exc.latency_ms,
                error=str(exc),
            )
        )
        db.flush()

        return ClassificationOutcome(
            classification=None,
            model_name=None,
            prompt_version=prompt_version,
            tokens_in=exc.tokens_in,
            tokens_out=exc.tokens_out,
            latency_ms=exc.latency_ms,
            cache_hit=False,
            needs_review=True,
            error=str(exc),
        )
