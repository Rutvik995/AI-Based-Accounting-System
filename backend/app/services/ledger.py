from __future__ import annotations

import uuid
from collections.abc import Mapping, Sequence
from datetime import date
from decimal import Decimal
from typing import Any

from pydantic import BaseModel, ConfigDict, Field, ValidationError, field_validator
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.entities import (
    Account,
    Document,
    Extraction,
    JournalEntry,
    JournalLine,
    Transaction,
    User,
)
from app.models.enums import TxnDirection, TxnStatus

ZERO = Decimal("0")

EXPENSE_CATEGORY_MAP: dict[str, str] = {
    "purchases": "Purchases",
    "purchase": "Purchases",
    "inventory": "Purchases",
    "cogs": "Purchases",
    "rent": "Rent",
    "utilities": "Utilities",
    "electricity": "Utilities",
    "internet": "Utilities",
    "water": "Utilities",
    "phone": "Utilities",
    "travel": "Travel",
    "transport": "Travel",
    "fuel": "Travel",
    "salaries": "Salaries",
    "salary": "Salaries",
    "payroll": "Salaries",
    "wages": "Salaries",
    "office supplies": "Office Supplies",
    "stationery": "Office Supplies",
    "supplies": "Office Supplies",
    "professional fees": "Professional Fees",
    "consulting": "Professional Fees",
    "legal": "Professional Fees",
    "audit": "Professional Fees",
    "bank charges": "Bank Charges",
    "bank fee": "Bank Charges",
    "miscellaneous": "Miscellaneous Expense",
    "miscellaneous expense": "Miscellaneous Expense",
    "other": "Miscellaneous Expense",
}

INCOME_CATEGORY_MAP: dict[str, str] = {
    "sales": "Sales Revenue",
    "sales revenue": "Sales Revenue",
    "revenue": "Sales Revenue",
    "service revenue": "Sales Revenue",
    "services": "Sales Revenue",
    "other income": "Other Income",
    "interest": "Other Income",
    "other": "Other Income",
    "miscellaneous": "Other Income",
}


class LedgerValidationError(ValueError):
    """Raised when transaction or journal entry data violates accounting invariants."""


class TransactionCreate(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    txn_date: date
    direction: TxnDirection
    amount: Decimal
    description: str | None = None
    counterparty: str | None = None
    currency: str = Field(default="INR", min_length=3, max_length=3)
    category: str | None = None
    status: TxnStatus = TxnStatus.POSTED
    source: str = "manual"
    confidence: Decimal | None = None
    document_id: uuid.UUID | None = None
    extraction_id: uuid.UUID | None = None
    created_by: uuid.UUID | None = None
    approved_by: uuid.UUID | None = None
    memo: str | None = None

    @field_validator("amount", mode="before")
    @classmethod
    def _validate_amount_decimal(cls, value: Any) -> Decimal:
        return _require_decimal(value, "amount")


class JournalLineInput(BaseModel):
    model_config = ConfigDict(arbitrary_types_allowed=True)

    account_id: uuid.UUID | None = None
    account_name: str | None = None
    debit: Decimal = ZERO
    credit: Decimal = ZERO

    @field_validator("debit", "credit", mode="before")
    @classmethod
    def _validate_money_decimal(cls, value: Any, info: Any) -> Decimal:
        return _require_decimal(value, info.field_name)


def _require_decimal(value: Any, field_name: str) -> Decimal:
    if isinstance(value, bool) or not isinstance(value, Decimal):
        raise LedgerValidationError(
            f"{field_name} must be a Decimal (never float), got {type(value).__name__}"
        )
    if value.is_nan() or value.is_infinite():
        raise LedgerValidationError(f"{field_name} must be a finite Decimal")
    return value


def _normalize_direction(direction: TxnDirection | str) -> TxnDirection:
    if isinstance(direction, TxnDirection):
        return direction
    try:
        return TxnDirection(direction.strip().lower())
    except (AttributeError, ValueError) as exc:
        raise LedgerValidationError(f"Invalid transaction direction: {direction!r}") from exc


def _resolve_category_account(direction: TxnDirection, category: str | None) -> str:
    key = (category or "").strip().lower()
    if direction == TxnDirection.SENT:
        return EXPENSE_CATEGORY_MAP.get(key, "Miscellaneous Expense")
    return INCOME_CATEGORY_MAP.get(key, "Sales Revenue")


def default_entry(
    direction: TxnDirection | str,
    category: str | None,
    amount: Decimal,
    tax: Decimal | None = ZERO,
    *,
    accounts_by_name: Mapping[str, uuid.UUID] | None = None,
    payment_account: str = "Bank",
) -> list[JournalLineInput]:
    """Build standard double-entry lines for an expense or income transaction.

    ``amount`` is the total transaction amount (including tax). When ``tax > 0``,
    the net base is ``amount - tax`` and GST Input (for ``sent``) or GST Output
    (for ``received``) is split out onto its own line.
    """
    norm_dir = _normalize_direction(direction)
    total = _require_decimal(amount, "amount")
    if total <= ZERO:
        raise LedgerValidationError(f"amount must be positive, got {total}")

    tax_amt = ZERO if tax is None else _require_decimal(tax, "tax")
    if tax_amt < ZERO:
        raise LedgerValidationError(f"tax cannot be negative, got {tax_amt}")
    if tax_amt >= total:
        raise LedgerValidationError(
            f"tax ({tax_amt}) must be strictly less than total amount ({total})"
        )

    base_amt = total - tax_amt
    category_account = _resolve_category_account(norm_dir, category)

    def _make_line(acc_name: str, *, debit: Decimal = ZERO, credit: Decimal = ZERO) -> JournalLineInput:
        acc_id = accounts_by_name.get(acc_name) if accounts_by_name is not None else None
        if accounts_by_name is not None and acc_id is None:
            raise LedgerValidationError(f"Account {acc_name!r} not found in chart of accounts")
        return JournalLineInput(
            account_id=acc_id,
            account_name=acc_name,
            debit=debit,
            credit=credit,
        )

    lines: list[JournalLineInput] = []
    if norm_dir == TxnDirection.SENT:
        lines.append(_make_line(category_account, debit=base_amt))
        if tax_amt > ZERO:
            lines.append(_make_line("GST Input", debit=tax_amt))
        lines.append(_make_line(payment_account, credit=total))
    else:
        lines.append(_make_line(payment_account, debit=total))
        lines.append(_make_line(category_account, credit=base_amt))
        if tax_amt > ZERO:
            lines.append(_make_line("GST Output", credit=tax_amt))

    return lines


def _coerce_txn_data(txn_data: TransactionCreate | Mapping[str, Any]) -> TransactionCreate:
    if isinstance(txn_data, TransactionCreate):
        return txn_data
    if isinstance(txn_data, Mapping):
        try:
            return TransactionCreate(**dict(txn_data))
        except ValidationError as exc:
            raise LedgerValidationError(str(exc)) from exc
    raise LedgerValidationError("txn_data must be a TransactionCreate or mapping")


def _coerce_line(line: JournalLineInput | Mapping[str, Any]) -> JournalLineInput:
    if isinstance(line, JournalLineInput):
        return line
    if isinstance(line, Mapping):
        try:
            return JournalLineInput(**dict(line))
        except ValidationError as exc:
            raise LedgerValidationError(str(exc)) from exc
    raise LedgerValidationError("Each journal line must be a JournalLineInput or mapping")


def _validate_org_references(
    db: Session,
    org_id: uuid.UUID,
    txn: TransactionCreate,
    lines: Sequence[JournalLineInput],
) -> dict[int, uuid.UUID]:
    """Verify every referenced record belongs to org_id and resolve account IDs."""
    if txn.document_id is not None:
        doc = db.scalar(
            select(Document).where(Document.id == txn.document_id, Document.org_id == org_id)
        )
        if doc is None:
            raise LedgerValidationError(
                f"Document {txn.document_id} does not exist for organization {org_id}"
            )

    if txn.extraction_id is not None:
        ext = db.scalar(
            select(Extraction)
            .join(Document, Extraction.document_id == Document.id)
            .where(Extraction.id == txn.extraction_id, Document.org_id == org_id)
        )
        if ext is None:
            raise LedgerValidationError(
                f"Extraction {txn.extraction_id} does not exist for organization {org_id}"
            )

    for user_field, user_id in (("created_by", txn.created_by), ("approved_by", txn.approved_by)):
        if user_id is not None:
            user = db.scalar(select(User).where(User.id == user_id, User.org_id == org_id))
            if user is None:
                raise LedgerValidationError(
                    f"{user_field} user {user_id} does not belong to organization {org_id}"
                )

    org_accounts = db.scalars(
        select(Account).where(Account.org_id == org_id, Account.is_active.is_(True))
    ).all()
    by_id = {acc.id: acc for acc in org_accounts}
    by_name = {acc.name: acc for acc in org_accounts}

    resolved_account_ids: dict[int, uuid.UUID] = {}
    for idx, line in enumerate(lines):
        if line.account_id is not None:
            if line.account_id not in by_id:
                raise LedgerValidationError(
                    f"Account {line.account_id} does not belong to organization {org_id}"
                )
            resolved_account_ids[idx] = line.account_id
        elif line.account_name is not None:
            acc = by_name.get(line.account_name)
            if acc is None:
                raise LedgerValidationError(
                    f"Account {line.account_name!r} not found for organization {org_id}"
                )
            resolved_account_ids[idx] = acc.id
        else:
            raise LedgerValidationError(
                f"Journal line {idx} must specify account_id or account_name"
            )

    return resolved_account_ids


def _post_in_session(
    db: Session,
    org_id: uuid.UUID,
    txn: TransactionCreate,
    coerced_lines: list[JournalLineInput],
) -> Transaction:
    amount = _require_decimal(txn.amount, "amount")
    if amount <= ZERO:
        raise LedgerValidationError(f"Transaction amount must be positive, got {amount}")

    if txn.source not in ("auto", "reviewed", "manual"):
        raise LedgerValidationError(f"Invalid transaction source: {txn.source!r}")

    if len(coerced_lines) < 2:
        raise LedgerValidationError(
            f"Double-entry requires at least 2 journal lines, got {len(coerced_lines)}"
        )

    total_debit = ZERO
    total_credit = ZERO
    validated_amounts: list[tuple[Decimal, Decimal]] = []

    for idx, line in enumerate(coerced_lines):
        debit = _require_decimal(line.debit, f"lines[{idx}].debit")
        credit = _require_decimal(line.credit, f"lines[{idx}].credit")

        if debit < ZERO or credit < ZERO:
            raise LedgerValidationError(
                f"Journal line {idx} cannot have negative amounts (debit={debit}, credit={credit})"
            )
        if debit > ZERO and credit > ZERO:
            raise LedgerValidationError(
                f"Journal line {idx} cannot have both debit ({debit}) and credit ({credit}) > 0"
            )
        if debit == ZERO and credit == ZERO:
            raise LedgerValidationError(
                f"Journal line {idx} must have either debit > 0 or credit > 0"
            )

        total_debit += debit
        total_credit += credit
        validated_amounts.append((debit, credit))

    if total_debit != total_credit:
        raise LedgerValidationError(
            f"Unbalanced journal entry: total debits ({total_debit}) != total credits ({total_credit})"
        )

    resolved_accounts = _validate_org_references(db, org_id, txn, coerced_lines)

    db_txn = Transaction(
        org_id=org_id,
        document_id=txn.document_id,
        extraction_id=txn.extraction_id,
        txn_date=txn.txn_date,
        description=txn.description,
        counterparty=txn.counterparty,
        direction=_normalize_direction(txn.direction),
        amount=amount,
        currency=txn.currency.upper(),
        category=txn.category,
        status=txn.status,
        source=txn.source,
        confidence=txn.confidence,
        created_by=txn.created_by,
        approved_by=txn.approved_by,
    )
    db.add(db_txn)
    db.flush()

    entry = JournalEntry(
        org_id=org_id,
        transaction_id=db_txn.id,
        entry_date=txn.txn_date,
        memo=txn.memo or txn.description,
    )
    db.add(entry)
    db.flush()

    for idx, (debit, credit) in enumerate(validated_amounts):
        db.add(
            JournalLine(
                journal_entry_id=entry.id,
                account_id=resolved_accounts[idx],
                debit=debit,
                credit=credit,
            )
        )

    db.flush()
    return db_txn


def post_transaction(
    org_id: uuid.UUID,
    txn_data: TransactionCreate | Mapping[str, Any],
    lines: Sequence[JournalLineInput | Mapping[str, Any]],
    *,
    db: Session | None = None,
) -> Transaction:
    """Create a Transaction, JournalEntry, and JournalLines in one DB transaction."""
    txn = _coerce_txn_data(txn_data)
    coerced_lines = [_coerce_line(line) for line in lines]

    if db is None:
        with SessionLocal() as session:
            with session.begin():
                result = _post_in_session(session, org_id, txn, coerced_lines)
                session.refresh(result)
                return result

    if db.in_transaction():
        return _post_in_session(db, org_id, txn, coerced_lines)

    with db.begin():
        return _post_in_session(db, org_id, txn, coerced_lines)
