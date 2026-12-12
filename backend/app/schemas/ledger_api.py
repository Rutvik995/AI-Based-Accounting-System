from __future__ import annotations

import uuid
from datetime import date, datetime
from decimal import Decimal

from pydantic import BaseModel, ConfigDict, Field

from app.models.enums import AccountType, TxnDirection, TxnStatus


class TransactionOut(BaseModel):
    model_config = ConfigDict(from_attributes=True)

    id: uuid.UUID
    org_id: uuid.UUID
    document_id: uuid.UUID | None = None
    extraction_id: uuid.UUID | None = None
    txn_date: date
    description: str | None = None
    counterparty: str | None = None
    direction: TxnDirection
    amount: Decimal
    currency: str
    category: str | None = None
    status: TxnStatus
    source: str
    confidence: Decimal | None = None
    created_by: uuid.UUID | None = None
    approved_by: uuid.UUID | None = None
    created_at: datetime


class LedgerLineOut(BaseModel):
    line_id: uuid.UUID
    journal_entry_id: uuid.UUID
    transaction_id: uuid.UUID
    entry_date: date
    memo: str | None = None
    counterparty: str | None = None
    status: TxnStatus
    debit: Decimal
    credit: Decimal


class AccountLedgerOut(BaseModel):
    account_id: uuid.UUID
    code: str
    name: str
    type: AccountType
    total_debit: Decimal
    total_credit: Decimal
    net_balance: Decimal
    lines: list[LedgerLineOut] = Field(default_factory=list)


class LedgerResponse(BaseModel):
    accounts: list[AccountLedgerOut]


class MonthlySummaryRow(BaseModel):
    month: str
    income: Decimal
    expense: Decimal
    net: Decimal


class CategorySummaryRow(BaseModel):
    category: str
    direction: TxnDirection
    total: Decimal
    count: int


class TrialBalanceRow(BaseModel):
    account_id: uuid.UUID
    code: str
    name: str
    type: AccountType
    total_debit: Decimal
    total_credit: Decimal
    balance: Decimal


class ReportsSummaryResponse(BaseModel):
    by_month: list[MonthlySummaryRow]
    by_category: list[CategorySummaryRow]
    trial_balance: list[TrialBalanceRow]
    grand_total_debit: Decimal
    grand_total_credit: Decimal
