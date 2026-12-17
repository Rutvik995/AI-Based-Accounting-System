from pathlib import Path

from fastapi.testclient import TestClient

from app.core.config import Settings
from app.main import app


def test_health_endpoint() -> None:
    client = TestClient(app)
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_settings_defaults() -> None:
    cfg = Settings(_env_file=None)
    assert cfg.AUTO_POST_THRESHOLD == 0.85
    assert cfg.MAX_IMAGE_SIDE == 1600
    assert cfg.STORAGE_DIR == Path("./storage")
    assert cfg.GROQ_VISION_MODEL == ""
    assert cfg.GROQ_TEXT_MODEL == ""
    assert cfg.ALLOW_AUTO_LOGIN is False
    assert cfg.JWT_EXPIRE_MINUTES == 1440
