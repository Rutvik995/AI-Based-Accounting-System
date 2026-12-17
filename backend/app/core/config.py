from functools import lru_cache
from pathlib import Path

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict


class Settings(BaseSettings):
    """Application configuration loaded from environment variables and .env."""

    model_config = SettingsConfigDict(
        env_file=(".env", "../.env"),
        env_file_encoding="utf-8",
        extra="ignore",
    )

    DATABASE_URL: str = (
        "postgresql+psycopg://accounting:accounting_dev@localhost:5432/accounting"
    )
    GROQ_API_KEY: str = ""
    GROQ_VISION_MODEL: str = ""
    GROQ_TEXT_MODEL: str = ""
    AUTO_POST_THRESHOLD: float = Field(default=0.85, ge=0.0, le=1.0)
    STORAGE_DIR: Path = Path("./storage")
    MAX_IMAGE_SIDE: int = Field(default=1600, gt=0)

    JWT_SECRET_KEY: str = "dev-insecure-jwt-secret-change-in-env"
    JWT_ALGORITHM: str = "HS256"
    JWT_EXPIRE_MINUTES: int = Field(default=1440, gt=0)
    ALLOW_AUTO_LOGIN: bool = False
    CORS_ORIGINS: str = (
        "http://localhost:3000,http://127.0.0.1:3000,"
        "http://localhost:3001,http://127.0.0.1:3001"
    )


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance."""
    return Settings()


settings = get_settings()
