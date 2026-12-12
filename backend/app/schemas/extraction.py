from __future__ import annotations

from datetime import date as DateType
from decimal import Decimal
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

from app.models.enums import DocType, TxnDirection


def _coerce_decimal(value: Any) -> Decimal | None:
    if value is None:
        return None
    if isinstance(value, bool):
        raise ValueError("Boolean is not a valid monetary/numeric value")
    if isinstance(value, Decimal):
        return value
    if isinstance(value, (int, str)):
        text = str(value).strip()
        if text == "":
            return None
        return Decimal(text)
    if isinstance(value, float):
        return Decimal(str(value))
    raise ValueError(f"Invalid numeric value: {value!r}")


class Classification(BaseModel):
    doc_type: DocType
    confidence: float = Field(ge=0.0, le=1.0)
    reason: str


class InvoiceLineItem(BaseModel):
    description: str | None = None
    quantity: Decimal | None = None
    unit_price: Decimal | None = None
    amount: Decimal | None = None
    hsn_code: str | None = None

    @field_validator("quantity", "unit_price", "amount", mode="before")
    @classmethod
    def _parse_decimal(cls, value: Any) -> Decimal | None:
        return _coerce_decimal(value)


class InvoiceOrReceipt(BaseModel):
    vendor_name: str | None = None
    vendor_gstin: str | None = None
    buyer_name: str | None = None
    buyer_gstin: str | None = None
    invoice_number: str | None = None
    invoice_date: DateType | None = None
    due_date: DateType | None = None
    line_items: list[InvoiceLineItem] = Field(default_factory=list)
    subtotal: Decimal | None = None
    cgst: Decimal | None = None
    sgst: Decimal | None = None
    igst: Decimal | None = None
    total_tax: Decimal | None = None
    total_amount: Decimal | None = None
    currency: str = "INR"
    payment_method: str | None = None
    uncertain_fields: list[str] = Field(default_factory=list)

    @field_validator(
        "subtotal",
        "cgst",
        "sgst",
        "igst",
        "total_tax",
        "total_amount",
        mode="before",
    )
    @classmethod
    def _parse_decimal(cls, value: Any) -> Decimal | None:
        return _coerce_decimal(value)

    @field_validator("currency", mode="before")
    @classmethod
    def _default_currency(cls, value: Any) -> str:
        if value is None or str(value).strip() == "":
            return "INR"
        return str(value).strip().upper()


class Cheque(BaseModel):
    payee_name: str | None = None
    amount_in_figures: Decimal | None = None
    amount_in_words: str | None = None
    cheque_date: DateType | None = None
    bank_name: str | None = None
    ifsc: str | None = None
    cheque_number: str | None = None
    account_last4: str | None = None
    is_crossed: bool | None = None
    signature_present: bool | None = None
    uncertain_fields: list[str] = Field(default_factory=list)

    @field_validator("amount_in_figures", mode="before")
    @classmethod
    def _parse_decimal(cls, value: Any) -> Decimal | None:
        return _coerce_decimal(value)

    @field_validator("account_last4", mode="before")
    @classmethod
    def _keep_last4(cls, value: Any) -> str | None:
        if value is None:
            return None
        digits = "".join(ch for ch in str(value) if ch.isdigit())
        if not digits:
            return None
        return digits[-4:]


class BankStatementRow(BaseModel):
    date: DateType | None = None
    description: str | None = None
    debit: Decimal | None = None
    credit: Decimal | None = None
    balance: Decimal | None = None

    @field_validator("debit", "credit", "balance", mode="before")
    @classmethod
    def _parse_decimal(cls, value: Any) -> Decimal | None:
        return _coerce_decimal(value)


class BankStatement(BaseModel):
    account_holder: str | None = None
    period_start: DateType | None = None
    period_end: DateType | None = None
    rows: list[BankStatementRow] = Field(default_factory=list)
    uncertain_fields: list[str] = Field(default_factory=list)


class ExpenseListRow(BaseModel):
    date: DateType | None = None
    description: str | None = None
    amount: Decimal | None = None
    direction: TxnDirection | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _parse_decimal(cls, value: Any) -> Decimal | None:
        return _coerce_decimal(value)


class ExpenseList(BaseModel):
    rows: list[ExpenseListRow] = Field(default_factory=list)
    uncertain_fields: list[str] = Field(default_factory=list)


class ColumnMapping(BaseModel):
    """LLM column mapping for CSV/XLSX bank statements and expense lists."""

    doc_type: Literal["bank_statement", "expense_list"] = "expense_list"
    date_column: str
    description_column: str
    counterparty_column: str | None = None
    debit_column: str | None = None
    credit_column: str | None = None
    amount_column: str | None = None
    direction_column: str | None = None
    balance_column: str | None = None
    default_direction: TxnDirection = TxnDirection.SENT
    uncertain_fields: list[str] = Field(default_factory=list)
