from __future__ import annotations

from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.enums import DocType, TxnDirection


def _parse_dec(value: Any) -> Decimal:
    if value is None or value == "":
        return Decimal("0.00")
    if isinstance(value, bool):
        raise ValueError("Boolean is not valid money")
    if isinstance(value, Decimal):
        return value
    return Decimal(str(value).replace(",", "").strip())


class EvalJournalLineTruth(BaseModel):
    model_config = ConfigDict(extra="ignore")

    account_code: str | None = None
    account_name: str | None = None
    debit: Decimal = Decimal("0.00")
    credit: Decimal = Decimal("0.00")

    @field_validator("debit", "credit", mode="before")
    @classmethod
    def _dec(cls, value: Any) -> Decimal:
        return _parse_dec(value)


class EvalGroundTruth(BaseModel):
    model_config = ConfigDict(extra="ignore")

    doc_type: DocType
    fields: dict[str, Any] = Field(default_factory=dict)
    journal_lines: list[EvalJournalLineTruth] = Field(default_factory=list)


class SingleShotOutput(BaseModel):
    """Schema for baseline_single_shot VLM response."""

    model_config = ConfigDict(extra="ignore")

    doc_type: DocType
    confidence: float = Field(default=0.5, ge=0.0, le=1.0)
    fields: dict[str, Any] = Field(default_factory=dict)
    direction: TxnDirection = TxnDirection.SENT
    category: str = "Miscellaneous Expense"
    journal_lines: list[EvalJournalLineTruth] = Field(default_factory=list)
    reason: str = ""
    uncertain_fields: list[str] = Field(default_factory=list)
