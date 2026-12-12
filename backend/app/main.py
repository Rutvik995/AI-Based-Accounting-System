from fastapi import FastAPI

from app.core.config import settings

app = FastAPI(title="AI Accounting Assistant", version="0.1.0")


@app.get("/health")
def health_check() -> dict[str, str]:
    """Return basic service health status."""
    _ = settings.AUTO_POST_THRESHOLD
    return {"status": "ok"}
