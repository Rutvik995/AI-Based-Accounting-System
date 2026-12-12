from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.accounts import router as accounts_router
from app.api.auth import router as auth_router
from app.api.documents import router as documents_router
from app.api.ledger import router as ledger_router
from app.core.config import settings

app = FastAPI(title="AI Accounting Assistant", version="0.1.0")
origins = [o.strip() for o in settings.CORS_ORIGINS.split(",") if o.strip()]
app.add_middleware(
    CORSMiddleware,
    allow_origins=origins,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)
app.include_router(auth_router)
app.include_router(documents_router)
app.include_router(accounts_router)
app.include_router(ledger_router)


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service health status."""
    _ = settings.AUTO_POST_THRESHOLD
    return {"status": "ok"}
