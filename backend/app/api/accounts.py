from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.core.security import get_current_user
from app.db.session import get_db
from app.models.entities import Account, User
from app.schemas.accounts import AccountCreate, AccountOut

router = APIRouter(prefix="/accounts", tags=["accounts"])


@router.get("", response_model=list[AccountOut])
def list_accounts(
    include_inactive: bool = Query(default=False),
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> list[AccountOut]:
    """List Chart of Accounts entries for the authenticated user's organization."""
    stmt = select(Account).where(Account.org_id == current_user.org_id)
    if not include_inactive:
        stmt = stmt.where(Account.is_active.is_(True))
    stmt = stmt.order_by(Account.code.asc())
    rows = db.scalars(stmt).all()
    return [AccountOut.model_validate(acc) for acc in rows]


@router.post("", response_model=AccountOut, status_code=status.HTTP_201_CREATED)
def create_account(
    payload: AccountCreate,
    current_user: User = Depends(get_current_user),
    db: Session = Depends(get_db),
) -> AccountOut:
    """Create a new Chart of Accounts entry scoped to the authenticated user's organization."""
    clean_code = payload.code.strip()
    clean_name = payload.name.strip()
    if not clean_code or not clean_name:
        raise HTTPException(
            status_code=status.HTTP_400_BAD_REQUEST,
            detail="Account code and name must not be blank.",
        )

    existing = db.scalar(
        select(Account).where(
            Account.org_id == current_user.org_id,
            Account.code == clean_code,
        )
    )
    if existing is not None:
        raise HTTPException(
            status_code=status.HTTP_409_CONFLICT,
            detail=f"Account code {clean_code!r} already exists in this organization.",
        )

    if payload.parent_id is not None:
        parent = db.scalar(
            select(Account).where(
                Account.id == payload.parent_id,
                Account.org_id == current_user.org_id,
            )
        )
        if parent is None:
            raise HTTPException(
                status_code=status.HTTP_404_NOT_FOUND,
                detail=f"Parent account {payload.parent_id} not found in this organization.",
            )

    acc = Account(
        org_id=current_user.org_id,
        code=clean_code,
        name=clean_name,
        type=payload.type,
        parent_id=payload.parent_id,
        is_active=payload.is_active,
    )
    db.add(acc)
    db.commit()
    db.refresh(acc)
    return AccountOut.model_validate(acc)
