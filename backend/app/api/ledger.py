from __future__ import annotations

import uuid
from collections import defaultdict
from datetime import date
from decimal import Decimal

from fastapi import APIRouter, Depends, Query
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.session import get_db
from app.models.entities import Account, JournalEntry, JournalLine, Transaction, User
from app.models.enums import TxnDirection, TxnStatus
from app.schemas.ledger_api import (
    AccountLedgerOut,
    CategorySummaryRow,
    LedgerLineOut,
    LedgerResponse,
    MonthlySummaryRow,
    ReportsSummaryResponse,
    TransactionOut,
    TrialBalanceRow,
)

router = APIRouter(tags=["ledger"])

ZERO = Decimal("0.00")


@router.get("/transactions", response_model=list[TransactionOut])
def list_transactions(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    category: str | None = Query(default=None),
    direction: TxnDirection | None = Query(default=None),
    status_filter: TxnStatus | None = Query(default=None, alias="status"),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[TransactionOut]:
    """List transactions for the authenticated user's organization with optional filters."""
    stmt = select(Transaction).where(Transaction.org_id == current_user.org_id)
    if start_date is not None:
        stmt = stmt.where(Transaction.txn_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(Transaction.txn_date <= end_date)
    if category is not None and category.strip():
        stmt = stmt.where(func.lower(Transaction.category) == category.strip().lower())
    if direction is not None:
        stmt = stmt.where(Transaction.direction == direction)
    if status_filter is not None:
        stmt = stmt.where(Transaction.status == status_filter)

    stmt = stmt.order_by(Transaction.txn_date.desc(), Transaction.created_at.desc())
    txns = db.scalars(stmt).all()
    return [TransactionOut.model_validate(t) for t in txns]


@router.get("/ledger", response_model=LedgerResponse)
def get_ledger(
    account_id: uuid.UUID | None = Query(default=None),
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    include_drafts: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> LedgerResponse:
    """Return journal lines grouped by account for the authenticated user's organization."""
    stmt = (
        select(JournalLine, JournalEntry, Transaction, Account)
        .join(JournalEntry, JournalLine.journal_entry_id == JournalEntry.id)
        .join(Transaction, JournalEntry.transaction_id == Transaction.id)
        .join(Account, JournalLine.account_id == Account.id)
        .where(
            JournalEntry.org_id == current_user.org_id,
            Transaction.org_id == current_user.org_id,
            Account.org_id == current_user.org_id,
        )
    )
    if account_id is not None:
        stmt = stmt.where(Account.id == account_id)
    if start_date is not None:
        stmt = stmt.where(JournalEntry.entry_date >= start_date)
    if end_date is not None:
        stmt = stmt.where(JournalEntry.entry_date <= end_date)
    if include_drafts:
        stmt = stmt.where(Transaction.status.in_([TxnStatus.POSTED, TxnStatus.DRAFT]))
    else:
        stmt = stmt.where(Transaction.status == TxnStatus.POSTED)

    stmt = stmt.order_by(Account.code.asc(), JournalEntry.entry_date.asc(), JournalEntry.created_at.asc())
    rows = db.execute(stmt).all()

    grouped: dict[uuid.UUID, dict[str, object]] = {}
    for jl, entry, txn, acc in rows:
        bucket = grouped.get(acc.id)
        if bucket is None:
            bucket = {
                "account": acc,
                "total_debit": ZERO,
                "total_credit": ZERO,
                "lines": [],
            }
            grouped[acc.id] = bucket
        bucket["total_debit"] = bucket["total_debit"] + jl.debit  # type: ignore[operator]
        bucket["total_credit"] = bucket["total_credit"] + jl.credit  # type: ignore[operator]
        bucket["lines"].append(  # type: ignore[union-attr]
            LedgerLineOut(
                line_id=jl.id,
                journal_entry_id=entry.id,
                transaction_id=txn.id,
                entry_date=entry.entry_date,
                memo=entry.memo,
                counterparty=txn.counterparty,
                status=txn.status,
                debit=jl.debit,
                credit=jl.credit,
            )
        )

    account_groups = []
    for bucket in grouped.values():
        acc: Account = bucket["account"]  # type: ignore[assignment]
        total_debit: Decimal = bucket["total_debit"]  # type: ignore[assignment]
        total_credit: Decimal = bucket["total_credit"]  # type: ignore[assignment]
        account_groups.append(
            AccountLedgerOut(
                account_id=acc.id,
                code=acc.code,
                name=acc.name,
                type=acc.type,
                total_debit=total_debit,
                total_credit=total_credit,
                net_balance=total_debit - total_credit,
                lines=bucket["lines"],  # type: ignore[arg-type]
            )
        )

    return LedgerResponse(accounts=account_groups)


@router.get("/reports/summary", response_model=ReportsSummaryResponse)
def get_reports_summary(
    start_date: date | None = Query(default=None),
    end_date: date | None = Query(default=None),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> ReportsSummaryResponse:
    """Compute income vs expense by month & category and trial balance using Decimal."""
    txn_stmt = select(Transaction).where(
        Transaction.org_id == current_user.org_id,
        Transaction.status == TxnStatus.POSTED,
    )
    if start_date is not None:
        txn_stmt = txn_stmt.where(Transaction.txn_date >= start_date)
    if end_date is not None:
        txn_stmt = txn_stmt.where(Transaction.txn_date <= end_date)
    posted_txns = db.scalars(txn_stmt).all()

    month_totals: dict[str, dict[str, Decimal]] = defaultdict(
        lambda: {"income": ZERO, "expense": ZERO}
    )
    cat_totals: dict[tuple[str, TxnDirection], dict[str, object]] = {}

    for txn in posted_txns:
        month_key = txn.txn_date.strftime("%Y-%m")
        dir_val = txn.direction if isinstance(txn.direction, TxnDirection) else TxnDirection(txn.direction)
        if dir_val == TxnDirection.RECEIVED:
            month_totals[month_key]["income"] += txn.amount
        else:
            month_totals[month_key]["expense"] += txn.amount

        cat_name = txn.category or "Uncategorized"
        cat_key = (cat_name, dir_val)
        if cat_key not in cat_totals:
            cat_totals[cat_key] = {"total": ZERO, "count": 0}
        cat_totals[cat_key]["total"] = cat_totals[cat_key]["total"] + txn.amount  # type: ignore[operator]
        cat_totals[cat_key]["count"] = int(cat_totals[cat_key]["count"]) + 1  # type: ignore[arg-type]

    by_month = [
        MonthlySummaryRow(
            month=m,
            income=vals["income"],
            expense=vals["expense"],
            net=vals["income"] - vals["expense"],
        )
        for m, vals in sorted(month_totals.items())
    ]

    by_category = [
        CategorySummaryRow(
            category=cat,
            direction=direction,
            total=vals["total"],  # type: ignore[arg-type]
            count=int(vals["count"]),  # type: ignore[arg-type]
        )
        for (cat, direction), vals in sorted(
            cat_totals.items(),
            key=lambda item: item[1]["total"],  # type: ignore[arg-type, return-value]
            reverse=True,
        )
    ]

    # Trial balance from posted journal lines
    tb_stmt = (
        select(
            Account.id,
            Account.code,
            Account.name,
            Account.type,
            func.coalesce(func.sum(JournalLine.debit), 0),
            func.coalesce(func.sum(JournalLine.credit), 0),
        )
        .join(JournalLine, JournalLine.account_id == Account.id)
        .join(JournalEntry, JournalLine.journal_entry_id == JournalEntry.id)
        .join(Transaction, JournalEntry.transaction_id == Transaction.id)
        .where(
            Account.org_id == current_user.org_id,
            JournalEntry.org_id == current_user.org_id,
            Transaction.org_id == current_user.org_id,
            Transaction.status == TxnStatus.POSTED,
        )
    )
    if start_date is not None:
        tb_stmt = tb_stmt.where(JournalEntry.entry_date >= start_date)
    if end_date is not None:
        tb_stmt = tb_stmt.where(JournalEntry.entry_date <= end_date)

    tb_stmt = tb_stmt.group_by(Account.id, Account.code, Account.name, Account.type).order_by(
        Account.code.asc()
    )
    tb_rows_raw = db.execute(tb_stmt).all()

    trial_balance: list[TrialBalanceRow] = []
    grand_debit = ZERO
    grand_credit = ZERO
    for acc_id, code, name, acc_type, deb, cred in tb_rows_raw:
        deb_dec = Decimal(deb)
        cred_dec = Decimal(cred)
        grand_debit += deb_dec
        grand_credit += cred_dec
        trial_balance.append(
            TrialBalanceRow(
                account_id=acc_id,
                code=code,
                name=name,
                type=acc_type,
                total_debit=deb_dec,
                total_credit=cred_dec,
                balance=deb_dec - cred_dec,
            )
        )

    return ReportsSummaryResponse(
        by_month=by_month,
        by_category=by_category,
        trial_balance=trial_balance,
        grand_total_debit=grand_debit,
        grand_total_credit=grand_credit,
    )
