from __future__ import annotations

import hashlib
import secrets
import uuid
from dataclasses import dataclass

from sqlalchemy import select
from sqlalchemy.orm import Session

from app.db.session import SessionLocal
from app.models.entities import Account, Organization, User
from app.models.enums import AccountType

DEMO_ORG_NAME = "Demo India Pvt Ltd"
DEMO_USER_EMAIL = "demo@accounting.local"
DEMO_USER_NAME = "Demo Accountant"

DEFAULT_INDIAN_COA: tuple[tuple[str, str, AccountType], ...] = (
    ("1000", "Cash", AccountType.ASSET),
    ("1010", "Bank", AccountType.ASSET),
    ("1100", "Accounts Receivable", AccountType.ASSET),
    ("1200", "GST Input", AccountType.ASSET),
    ("2000", "Accounts Payable", AccountType.LIABILITY),
    ("2100", "GST Output", AccountType.LIABILITY),
    ("3000", "Owner's Capital", AccountType.EQUITY),
    ("4000", "Sales Revenue", AccountType.INCOME),
    ("4100", "Other Income", AccountType.INCOME),
    ("5000", "Purchases", AccountType.EXPENSE),
    ("5100", "Rent", AccountType.EXPENSE),
    ("5200", "Utilities", AccountType.EXPENSE),
    ("5300", "Travel", AccountType.EXPENSE),
    ("5400", "Salaries", AccountType.EXPENSE),
    ("5500", "Office Supplies", AccountType.EXPENSE),
    ("5600", "Professional Fees", AccountType.EXPENSE),
    ("5700", "Bank Charges", AccountType.EXPENSE),
    ("5900", "Miscellaneous Expense", AccountType.EXPENSE),
)


@dataclass(frozen=True)
class SeedResult:
    organization: Organization
    user: User
    accounts_by_name: dict[str, Account]


def _hash_password(password: str) -> str:
    salt = secrets.token_hex(16)
    dk = hashlib.pbkdf2_hmac("sha256", password.encode("utf-8"), salt.encode("utf-8"), 100_000)
    return f"pbkdf2_sha256${salt}${dk.hex()}"


def seed_chart_of_accounts(db: Session, org_id: uuid.UUID) -> dict[str, Account]:
    """Ensure the default Indian chart of accounts exists for an organization."""
    existing = db.scalars(select(Account).where(Account.org_id == org_id)).all()
    by_code = {acc.code: acc for acc in existing}

    for code, name, acc_type in DEFAULT_INDIAN_COA:
        if code not in by_code:
            account = Account(
                org_id=org_id,
                code=code,
                name=name,
                type=acc_type,
                is_active=True,
            )
            db.add(account)
            by_code[code] = account

    db.flush()
    return {acc.name: acc for acc in by_code.values()}


def seed_demo_data(db: Session) -> SeedResult:
    """Create (idempotently) a demo organization, demo user, and default Indian COA."""
    org = db.scalar(select(Organization).where(Organization.name == DEMO_ORG_NAME))
    if org is None:
        org = Organization(name=DEMO_ORG_NAME)
        db.add(org)
        db.flush()

    user = db.scalar(select(User).where(User.email == DEMO_USER_EMAIL))
    if user is None:
        user = User(
            org_id=org.id,
            email=DEMO_USER_EMAIL,
            password_hash=_hash_password("demo-password-change-me"),
            name=DEMO_USER_NAME,
        )
        db.add(user)
        db.flush()

    accounts_by_name = seed_chart_of_accounts(db, org.id)
    return SeedResult(organization=org, user=user, accounts_by_name=accounts_by_name)


def main() -> None:
    """CLI entrypoint to seed demo data into the configured database."""
    with SessionLocal() as db:
        with db.begin():
            result = seed_demo_data(db)
            print(
                f"Seeded org={result.organization.id} ({result.organization.name}), "
                f"user={result.user.email}, accounts={len(result.accounts_by_name)}"
            )


if __name__ == "__main__":
    main()
