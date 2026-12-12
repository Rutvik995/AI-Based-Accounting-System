from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, field_validator

from app.models.enums import DocStatus, DocType, TxnDirection, TxnStatus


def _reject_float_decimal(value: Any) -> Decimal:
    if isinstance(value, bool) or isinstance(value, float):
        raise ValueError("Money values must be Decimal or numeric string, never float")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, str)):
        return Decimal(str(value).strip())
    raise ValueError(f"Invalid decimal value: {value!r}")


class DocumentUploadResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    org_id: uuid.UUID
    uploaded_by: uuid.UUID | None = None
    file_path: str
    original_filename: str | None = None
    mime_type: str | None = None
    sha256: str
    page_count: int
    doc_type: DocType
    status: DocStatus
    created_at: datetime
    duplicate: bool
    preprocessed_pages: list[str]
    ocr_pages: list[str]
    llm_page_batches: list[list[str]]


class ProcessDocumentRequest(BaseModel):
    use_ocr_crosscheck: bool = True
    use_validators: bool = True
    use_memory: bool = True
    use_confidence_gate: bool = True
    cheque_direction: TxnDirection | None = None


class DocumentProcessResponse(BaseModel):
    document_id: uuid.UUID
    status: DocStatus
    message: str


class DocumentSummary(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    org_id: uuid.UUID
    uploaded_by: uuid.UUID | None = None
    original_filename: str | None = None
    mime_type: str | None = None
    sha256: str
    page_count: int
    doc_type: DocType
    doc_type_confidence: Decimal | None = None
    overall_confidence: Decimal | None = None
    status: DocStatus
    created_at: datetime


class ExtractionDetailOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    version: int
    fields: dict[str, Any]
    ocr_text: str | None = None
    uncertain_fields: Any = None
    validation_results: list[dict[str, Any]] | None = None
    overall_confidence: Decimal | None = None
    model_name: str | None = None
    prompt_version: str | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    latency_ms: int | None = None
    created_at: datetime


class TraceEventOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: int
    node: str
    status: str
    input_summary: dict[str, Any] | None = None
    output_summary: dict[str, Any] | None = None
    tokens_in: int | None = None
    tokens_out: int | None = None
    duration_ms: int | None = None
    error: str | None = None
    created_at: datetime


class DocumentJournalLineOut(BaseModel):
    account_id: uuid.UUID
    account_code: str
    account_name: str
    debit: Decimal
    credit: Decimal


class DocumentMappingOut(BaseModel):
    transaction_id: uuid.UUID | None = None
    transaction_status: TxnStatus | None = None
    direction: TxnDirection | None = None
    category: str | None = None
    amount: Decimal | None = None
    counterparty: str | None = None
    txn_date: date | None = None
    reason: str | None = None
    lines: list[DocumentJournalLineOut] = Field(default_factory=list)


class DocumentRowOut(BaseModel):
    transaction_id: uuid.UUID
    row_index: int
    txn_date: date
    description: str | None = None
    counterparty: str | None = None
    direction: TxnDirection
    amount: Decimal
    category: str | None = None
    status: TxnStatus
    is_duplicate: bool = False
    duplicate_detail: str | None = None
    lines: list[DocumentJournalLineOut] = Field(default_factory=list)


class DocumentDetailResponse(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    org_id: uuid.UUID
    uploaded_by: uuid.UUID | None = None
    file_path: str
    original_filename: str | None = None
    mime_type: str | None = None
    sha256: str
    page_count: int
    doc_type: DocType
    doc_type_confidence: Decimal | None = None
    overall_confidence: Decimal | None = None
    status: DocStatus
    created_at: datetime
    cheque_direction: TxnDirection | None = None
    extraction: ExtractionDetailOut | None = None
    validation_results: list[dict[str, Any]] = Field(default_factory=list)
    mapping: DocumentMappingOut | None = None
    rows: list[DocumentRowOut] = Field(default_factory=list)
    trace_events: list[TraceEventOut] = Field(default_factory=list)


class ApproveJournalLineIn(BaseModel):
    account_id: uuid.UUID
    debit: Decimal = Decimal("0.00")
    credit: Decimal = Decimal("0.00")

    @field_validator("debit", "credit", mode="before")
    @classmethod
    def _validate_money(cls, value: Any) -> Decimal:
        return _reject_float_decimal(value)


class DocumentApproveRequest(BaseModel):
    edited_fields: dict[str, Any] | None = None
    lines: list[ApproveJournalLineIn] | None = None
    txn_date: date | None = None
    description: str | None = None
    counterparty: str | None = None
    direction: TxnDirection | None = None
    amount: Decimal | None = None
    category: str | None = None
    memo: str | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount(cls, value: Any) -> Decimal | None:
        if value is None:
            return None
        return _reject_float_decimal(value)


class DocumentApproveResponse(BaseModel):
    document_id: uuid.UUID
    status: DocStatus
    transaction_id: uuid.UUID
    corrections_saved: int
    memory_example_id: uuid.UUID


class DocumentRejectRequest(BaseModel):
    reason: str | None = None


class DocumentRejectResponse(BaseModel):
    document_id: uuid.UUID
    status: DocStatus
    reason: str | None = None
