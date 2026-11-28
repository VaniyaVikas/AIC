"""Application settings loaded from environment / .env."""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEV_SECRET = "dev-only-insecure-secret-key-change-me-0123456789"  # noqa: S105


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_file_encoding="utf-8", extra="ignore"
    )

    app_name: str = "AIC Enterprise"
    app_env: str = "development"
    debug: bool = False
    log_level: str = "INFO"

    secret_key: str = _DEV_SECRET
    jwt_algorithm: str = "HS256"
    access_token_minutes: int = 30
    refresh_token_days: int = 7
    max_failed_logins: int = 5
    lockout_minutes: int = 15

    database_url: str = "sqlite+aiosqlite:///./data/aic.db"
    checkpoint_db_path: str = "./data/checkpoints.db"
    checkpoint_postgres_url: str = ""
    redis_url: str = ""
    smtp_host: str = ""
    smtp_port: int = 587
    smtp_user: str = ""
    smtp_password: str = ""
    smtp_from: str = "aic@localhost"
    smtp_starttls: bool = True
    password_reset_minutes: int = 30
    web_url: str = "http://localhost:5000"
    reranker: str = "lexical"
    reranker_model: str = "cross-encoder/ms-marco-MiniLM-L-6-v2"
    mcp_readonly_dsn: str = ""

    llm_provider: str = "groq"
    groq_api_key: str = ""
    groq_base_url: str = ""
    groq_primary_model: str = "llama-3.3-70b-versatile"
    groq_fast_model: str = "llama-3.1-8b-instant"
    llm_timeout_seconds: float = 60.0
    llm_max_retries: int = 3

    cors_origins: list[str] = Field(default_factory=lambda: ["http://localhost:5173"])
    rate_limit_per_minute: int = 120
    auth_rate_limit_per_minute: int = 10

    workspace_dir: str = "./data/workspace"
    upload_dir: str = "./data/uploads"
    vector_dir: str = "./data/vector"
    max_upload_mb: int = 20

    admin_email: str = ""
    admin_password: str = ""
    mcp_enabled: bool = True
    embedder: str = "hashing"

    workflow_max_iterations: int = 3
    workflow_task_timeout_seconds: float = 120.0
    approval_expiry_hours: int = 24

    @property
    def is_production(self) -> bool:
        return self.app_env.lower() == "production"

    @model_validator(mode="after")
    def _validate_production(self) -> Settings:
        if self.is_production and (self.secret_key == _DEV_SECRET or len(self.secret_key) < 32):
            raise ValueError("SECRET_KEY must be set to a strong value (>=32 chars) in production")
        return self


@lru_cache
def get_settings() -> Settings:
    return Settings()
