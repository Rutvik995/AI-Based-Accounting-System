from __future__ import annotations

import uuid
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import TxnDirection


class MappingDecision(BaseModel):
    """Structured LLM accounting treatment decision (codes only; no arithmetic)."""

    model_config = ConfigDict(extra="ignore")

    direction: TxnDirection
    category: str
    primary_account_code: str
    payment_account_code: str
    tax_account_code: str | None = None
    reason: str
    uncertain_fields: list[str] = Field(default_factory=list)


class MappedJournalLine(BaseModel):
    """Balanced double-entry line with Python-computed Decimal amounts."""

    account_id: uuid.UUID
    account_code: str
    account_name: str
    debit: Decimal = Decimal("0.00")
    credit: Decimal = Decimal("0.00")


class MappingResult(BaseModel):
    """Final accounting mapping produced by agents/mapper.py."""

    direction: TxnDirection
    category: str
    lines: list[MappedJournalLine] = Field(default_factory=list)
    reason: str
    needs_review: bool = False
    matched_example_id: uuid.UUID | None = None
    matched_similarity: float | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    tokens_in: int = 0
    tokens_out: int = 0
    latency_ms: int = 0
