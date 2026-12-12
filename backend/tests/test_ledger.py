from __future__ import annotations

import uuid
from datetime import date
from decimal import Decimal
from pathlib import Path

import pytest
from alembic import command
from alembic.config import Config
from sqlalchemy import delete, select
from sqlalchemy.exc import DBAPIError, IntegrityError, InternalError, ProgrammingError

from app.core.config import settings
from app.db.seed import DEFAULT_INDIAN_COA, seed_chart_of_accounts, seed_demo_data
from app.db.session import SessionLocal
from app.models.entities import (
    Account,
    Document,
    JournalEntry,
    JournalLine,
    Organization,
    Transaction,
    User,
)
from app.models.enums import AccountType, TxnDirection, TxnStatus
from app.services.ledger import LedgerValidationError, default_entry, post_transaction


@pytest.fixture(scope="session")
def apply_migrations() -> None:
    """Ensure the test database has the latest Alembic schema applied."""
    alembic_ini = Path(__file__).resolve().parents[1] / "alembic.ini"
    cfg = Config(str(alembic_ini))
    cfg.set_main_option("sqlalchemy.url", settings.DATABASE_URL)
    command.upgrade(cfg, "head")


@pytest.fixture()
def org_with_coa(apply_migrations: None) -> tuple[Organization, dict[str, Account]]:
    """Create an isolated organization with the Indian COA and clean it up afterwards."""
    org_name = f"Test Org {uuid.uuid4()}"
    with SessionLocal() as db:
        with db.begin():
            org = Organization(name=org_name)
            db.add(org)
            db.flush()
            accounts = seed_chart_of_accounts(db, org.id)
            org_id = org.id
            account_ids = {name: acc.id for name, acc in accounts.items()}

    with SessionLocal() as db:
        loaded_org = db.scalar(select(Organization).where(Organization.id == org_id))
        loaded_accounts = {
            name: db.scalar(select(Account).where(Account.id == acc_id))
            for name, acc_id in account_ids.items()
        }

    assert loaded_org is not None
    assert all(acc is not None for acc in loaded_accounts.values())

    try:
        yield loaded_org, loaded_accounts  # type: ignore[misc]
    finally:
        with SessionLocal() as db:
            with db.begin():
                # journal_entries/lines cascade from transactions; clean remaining children
                db.execute(delete(Transaction).where(Transaction.org_id == org_id))
                db.execute(delete(Document).where(Document.org_id == org_id))
                db.execute(delete(Account).where(Account.org_id == org_id))
                db.execute(delete(User).where(User.org_id == org_id))
                db.execute(delete(Organization).where(Organization.id == org_id))


def test_seed_demo_data_is_idempotent(apply_migrations: None) -> None:
    with SessionLocal() as db:
        with db.begin():
            first = seed_demo_data(db)
            second = seed_demo_data(db)
            assert first.organization.id == second.organization.id
            assert first.user.id == second.user.id
            assert len(second.accounts_by_name) == len(DEFAULT_INDIAN_COA)
            for _, expected_name, _ in DEFAULT_INDIAN_COA:
                assert expected_name in second.accounts_by_name


def test_default_entry_expense_and_income_with_gst() -> None:
    expense_lines = default_entry("sent", "Rent", Decimal("1180.00"), Decimal("180.00"))
    assert len(expense_lines) == 3
    assert expense_lines[0].account_name == "Rent"
    assert expense_lines[0].debit == Decimal("1000.00")
    assert expense_lines[1].account_name == "GST Input"
    assert expense_lines[1].debit == Decimal("180.00")
    assert expense_lines[2].account_name == "Bank"
    assert expense_lines[2].credit == Decimal("1180.00")

    income_lines = default_entry("received", "Sales", Decimal("2360.00"), Decimal("360.00"))
    assert len(income_lines) == 3
    assert income_lines[0].account_name == "Bank"
    assert income_lines[0].debit == Decimal("2360.00")
    assert income_lines[1].account_name == "Sales Revenue"
    assert income_lines[1].credit == Decimal("2000.00")
    assert income_lines[2].account_name == "GST Output"
    assert income_lines[2].credit == Decimal("360.00")

    plain_expense = default_entry("sent", "Travel", Decimal("500.00"), Decimal("0"))
    assert len(plain_expense) == 2
    assert plain_expense[0].account_name == "Travel"
    assert plain_expense[0].debit == Decimal("500.00")
    assert plain_expense[1].account_name == "Bank"
    assert plain_expense[1].credit == Decimal("500.00")


def test_balanced_entry_posts(
    org_with_coa: tuple[Organization, dict[str, Account]],
) -> None:
    org, accounts = org_with_coa
    lines = default_entry(
        TxnDirection.SENT,
        "Office Supplies",
        Decimal("1180.00"),
        Decimal("180.00"),
        accounts_by_name={name: acc.id for name, acc in accounts.items()},
    )

    txn = post_transaction(
        org.id,
        {
            "txn_date": date(2026, 12, 12),
            "direction": TxnDirection.SENT,
            "amount": Decimal("1180.00"),
            "description": "Printer paper and toner",
            "counterparty": "PaperMart India",
            "category": "Office Supplies",
            "status": TxnStatus.POSTED,
            "source": "manual",
        },
        lines,
    )

    assert txn.org_id == org.id
    assert txn.amount == Decimal("1180.00")
    assert txn.currency == "INR"

    with SessionLocal() as db:
        entry = db.scalar(select(JournalEntry).where(JournalEntry.transaction_id == txn.id))
        assert entry is not None
        assert entry.org_id == org.id

        db_lines = db.scalars(
            select(JournalLine).where(JournalLine.journal_entry_id == entry.id)
        ).all()
        assert len(db_lines) == 3
        total_debit = sum((line.debit for line in db_lines), Decimal("0"))
        total_credit = sum((line.credit for line in db_lines), Decimal("0"))
        assert total_debit == Decimal("1180.00")
        assert total_credit == Decimal("1180.00")


def test_python_rejects_unbalanced_fewer_lines_and_float(
    org_with_coa: tuple[Organization, dict[str, Account]],
) -> None:
    org, accounts = org_with_coa
    base_txn = {
        "txn_date": date(2026, 12, 12),
        "direction": TxnDirection.SENT,
        "amount": Decimal("100.00"),
        "source": "manual",
    }

    with pytest.raises(LedgerValidationError, match="at least 2"):
        post_transaction(
            org.id,
            base_txn,
            [{"account_id": accounts["Rent"].id, "debit": Decimal("100.00")}],
        )

    with pytest.raises(LedgerValidationError, match="Unbalanced"):
        post_transaction(
            org.id,
            base_txn,
            [
                {"account_id": accounts["Rent"].id, "debit": Decimal("100.00")},
                {"account_id": accounts["Bank"].id, "credit": Decimal("90.00")},
            ],
        )

    with pytest.raises(LedgerValidationError, match="Decimal"):
        post_transaction(
            org.id,
            {**base_txn, "amount": 100.0},
            [
                {"account_id": accounts["Rent"].id, "debit": Decimal("100.00")},
                {"account_id": accounts["Bank"].id, "credit": Decimal("100.00")},
            ],
        )


def test_unbalanced_entry_rejected_by_database_trigger(
    org_with_coa: tuple[Organization, dict[str, Account]],
) -> None:
    """Bypass post_transaction and verify trg_entry_balanced fails at COMMIT."""
    org, accounts = org_with_coa

    with SessionLocal() as db:
        with pytest.raises((ProgrammingError, InternalError), match="unbalanced") as exc_info:
            with db.begin():
                txn = Transaction(
                    org_id=org.id,
                    txn_date=date(2026, 12, 12),
                    direction=TxnDirection.SENT,
                    amount=Decimal("500.00"),
                    source="manual",
                    status=TxnStatus.POSTED,
                )
                db.add(txn)
                db.flush()

                entry = JournalEntry(
                    org_id=org.id,
                    transaction_id=txn.id,
                    entry_date=date(2026, 12, 12),
                    memo="Bypass Python validation",
                )
                db.add(entry)
                db.flush()

                db.add(
                    JournalLine(
                        journal_entry_id=entry.id,
                        account_id=accounts["Rent"].id,
                        debit=Decimal("500.00"),
                        credit=Decimal("0"),
                    )
                )
                db.add(
                    JournalLine(
                        journal_entry_id=entry.id,
                        account_id=accounts["Bank"].id,
                        debit=Decimal("0"),
                        credit=Decimal("450.00"),
                    )
                )
                # Exiting `with db.begin():` commits and fires trg_entry_balanced
        assert "Journal entry" in str(exc_info.value)

    with SessionLocal() as db:
        remaining = db.scalars(select(Transaction).where(Transaction.org_id == org.id)).all()
        assert remaining == []


def test_org_id_isolation(
    org_with_coa: tuple[Organization, dict[str, Account]],
) -> None:
    org_a, accounts_a = org_with_coa

    with SessionLocal() as db:
        with db.begin():
            org_b = Organization(name=f"Other Org {uuid.uuid4()}")
            db.add(org_b)
            db.flush()
            accounts_b = seed_chart_of_accounts(db, org_b.id)
            org_b_id = org_b.id
            org_b_bank_id = accounts_b["Bank"].id

    try:
        # Cross-org account reference must be rejected
        with pytest.raises(LedgerValidationError, match="does not belong to organization"):
            post_transaction(
                org_a.id,
                {
                    "txn_date": date(2026, 12, 12),
                    "direction": TxnDirection.SENT,
                    "amount": Decimal("250.00"),
                    "source": "manual",
                },
                [
                    {"account_id": accounts_a["Utilities"].id, "debit": Decimal("250.00")},
                    {"account_id": org_b_bank_id, "credit": Decimal("250.00")},
                ],
            )

        # Post valid transaction in org_a and verify org_b queries see nothing
        txn_a = post_transaction(
            org_a.id,
            {
                "txn_date": date(2026, 12, 12),
                "direction": TxnDirection.SENT,
                "amount": Decimal("250.00"),
                "source": "manual",
            },
            default_entry("sent", "Utilities", Decimal("250.00")),
        )

        with SessionLocal() as db:
            org_a_txns = db.scalars(
                select(Transaction).where(Transaction.org_id == org_a.id)
            ).all()
            org_b_txns = db.scalars(
                select(Transaction).where(Transaction.org_id == org_b_id)
            ).all()
            assert [t.id for t in org_a_txns] == [txn_a.id]
            assert org_b_txns == []
    finally:
        with SessionLocal() as db:
            with db.begin():
                db.execute(delete(Transaction).where(Transaction.org_id == org_b_id))
                db.execute(delete(Account).where(Account.org_id == org_b_id))
                db.execute(delete(Organization).where(Organization.id == org_b_id))


def test_negative_amounts_rejected(
    org_with_coa: tuple[Organization, dict[str, Account]],
) -> None:
    org, accounts = org_with_coa

    # Python service rejects negative and zero transaction amounts
    for bad_amount in (Decimal("-100.00"), Decimal("0.00")):
        with pytest.raises(LedgerValidationError, match="positive"):
            post_transaction(
                org.id,
                {
                    "txn_date": date(2026, 12, 12),
                    "direction": TxnDirection.SENT,
                    "amount": bad_amount,
                    "source": "manual",
                },
                [
                    {"account_id": accounts["Rent"].id, "debit": Decimal("100.00")},
                    {"account_id": accounts["Bank"].id, "credit": Decimal("100.00")},
                ],
            )

    # Python service rejects negative line debit/credit
    with pytest.raises(LedgerValidationError, match="negative"):
        post_transaction(
            org.id,
            {
                "txn_date": date(2026, 12, 12),
                "direction": TxnDirection.SENT,
                "amount": Decimal("100.00"),
                "source": "manual",
            },
            [
                {"account_id": accounts["Rent"].id, "debit": Decimal("-100.00")},
                {"account_id": accounts["Bank"].id, "credit": Decimal("-100.00")},
            ],
        )

    # DB CHECK constraint rejects negative transaction amount if Python check is bypassed
    with SessionLocal() as db:
        with pytest.raises((IntegrityError, DBAPIError)):
            with db.begin():
                db.add(
                    Transaction(
                        org_id=org.id,
                        txn_date=date(2026, 12, 12),
                        direction=TxnDirection.SENT,
                        amount=Decimal("-50.00"),
                        source="manual",
                    )
                )
