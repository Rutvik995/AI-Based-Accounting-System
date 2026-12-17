from __future__ import annotations

from fastapi import APIRouter, Depends, HTTPException, Request, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session

from app.core.config import settings
from app.core.security import create_access_token, verify_password
from app.db.seed import seed_demo_data
from app.db.session import get_db
from app.models.entities import User
from app.schemas.auth import LoginRequest, TokenResponse

router = APIRouter(prefix="/auth", tags=["auth"])
_LOCALHOST_HOSTS = {"127.0.0.1", "::1", "localhost"}


def _token_response_for_user(user: User) -> TokenResponse:
    token = create_access_token(
        user_id=user.id,
        org_id=user.org_id,
        email=user.email,
    )
    return TokenResponse(
        access_token=token,
        user_id=user.id,
        org_id=user.org_id,
        email=user.email,
        name=user.name,
    )


@router.post("/login", response_model=TokenResponse)
def login(payload: LoginRequest, db: Session = Depends(get_db)) -> TokenResponse:
    """Authenticate user by email and password and issue a JWT access token."""
    clean_email = payload.email.strip().lower()
    user = db.scalar(select(User).where(func.lower(User.email) == clean_email))
    if user is None or not verify_password(payload.password, user.password_hash):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid email or password.",
            headers={"WWW-Authenticate": "Bearer"},
        )

    return _token_response_for_user(user)


@router.post("/auto", response_model=TokenResponse)
def auto_login(request: Request, db: Session = Depends(get_db)) -> TokenResponse:
    """Issue a dev-only workspace JWT when ALLOW_AUTO_LOGIN=true from localhost."""
    if not settings.ALLOW_AUTO_LOGIN:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail="Not found")

    client_host = request.client.host if request.client else None
    forwarded = request.headers.get("x-forwarded-for")
    if client_host not in _LOCALHOST_HOSTS or forwarded:
        raise HTTPException(status_code=status.HTTP_403_FORBIDDEN, detail="Localhost only")

    seeded = seed_demo_data(db)
    db.commit()
    return _token_response_for_user(seeded.user)
