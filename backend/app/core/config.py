"""Application configuration, read from environment variables or the project-root ``.env`` file."""

from functools import lru_cache
from typing import Literal

from pydantic import field_validator, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from app import PROJECT_ROOT, __version__

MIN_SECRET_KEY_LENGTH = 32
# Fragments that appear in sample keys; a real random key will not contain them.
_PLACEHOLDER_FRAGMENTS = ("change", "your-super-secret", "dev-secret", "placeholder", "replace")


def resolve_database_url(url: str) -> str:
    """Normalise a database URL.

    Relative SQLite paths are anchored at the project root, so the working directory never decides
    which database is opened. Bare PostgreSQL URLs are pointed at the installed psycopg 3 driver.
    """
    for prefix in ("postgresql://", "postgres://"):
        if url.startswith(prefix):
            return "postgresql+psycopg://" + url[len(prefix) :]

    sqlite_prefix = "sqlite:///"
    if url.startswith(sqlite_prefix):
        path = url[len(sqlite_prefix) :]
        is_absolute = path.startswith("/") or path[1:2] == ":"
        if path and path != ":memory:" and not is_absolute:
            return sqlite_prefix + (PROJECT_ROOT / path).resolve().as_posix()
    return url


class Settings(BaseSettings):
    """Validated settings. ``SECRET_KEY`` has no default on purpose."""

    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", case_sensitive=False, extra="ignore"
    )

    api_title: str = "Credit Card Fraud Detection API"
    api_version: str = __version__
    environment: Literal["development", "test", "production"] = "development"
    debug: bool = False
    log_level: str = "INFO"

    database_url: str = "sqlite:///fraud.db"

    secret_key: str
    algorithm: Literal["HS256", "HS384", "HS512"] = "HS256"
    access_token_expire_minutes: int = 30

    # Comma-separated list of browser origins allowed to call the API.
    cors_origins: str = "http://localhost:3000,http://localhost:5173"

    login_rate_limit_attempts: int = 5
    login_rate_limit_window_seconds: int = 300
    signup_rate_limit_attempts: int = 10
    signup_rate_limit_window_seconds: int = 3600

    # Only permits running scripts/seed_demo_data.py. It never affects authentication.
    demo_mode: bool = False
    serve_frontend: bool = True

    @field_validator("secret_key")
    @classmethod
    def _reject_weak_secret(cls, value: str) -> str:
        hint = "Run `python scripts/init_env.py` to generate one."
        if len(value) < MIN_SECRET_KEY_LENGTH:
            raise ValueError(f"SECRET_KEY must be at least {MIN_SECRET_KEY_LENGTH} characters. {hint}")
        if any(fragment in value.lower() for fragment in _PLACEHOLDER_FRAGMENTS):
            raise ValueError(f"SECRET_KEY looks like a placeholder. {hint}")
        return value

    @field_validator("database_url")
    @classmethod
    def _normalise_database_url(cls, value: str) -> str:
        return resolve_database_url(value)

    @model_validator(mode="after")
    def _check_production(self) -> "Settings":
        if self.environment == "production":
            if self.debug:
                raise ValueError("DEBUG must be false in production")
            if self.demo_mode:
                raise ValueError("DEMO_MODE must be false in production")
            if "*" in self.cors_origin_list:
                raise ValueError("Wildcard CORS origins are not allowed in production")
        return self

    @property
    def cors_origin_list(self) -> list[str]:
        return [origin.strip() for origin in self.cors_origins.split(",") if origin.strip()]


@lru_cache()
def get_settings() -> Settings:
    """Return the cached application settings."""
    return Settings()  # type: ignore[call-arg]  # values come from the environment
