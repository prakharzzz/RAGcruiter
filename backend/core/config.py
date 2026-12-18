"""Application configuration loaded from environment variables."""

from functools import lru_cache
from pydantic import field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

VALID_LOG_LEVELS = {"DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"}


class Settings(BaseSettings):
    """Runtime settings for RAGcruiter."""

    app_name: str = "RAGcruiter"
    app_version: str = "0.1.0"
    app_env: str = "development"
    debug: bool = False
    log_level: str = "INFO"
    api_v1_prefix: str = "/api/v1"

    # Hosted open-weight LLM providers (configured via environment only)
    groq_api_key: str | None = None
    groq_model: str = "llama-3.3-70b-versatile"
    openrouter_api_key: str | None = None
    openrouter_model: str = "meta-llama/llama-3.3-70b-instruct"

    upload_dir: str = "uploads"
    max_upload_size_bytes: int = 5 * 1024 * 1024  # 5 MB

    # PII detection & anonymization (local Presidio + spaCy)
    pii_spacy_model: str = "en_core_web_sm"
    pii_confidence_threshold: float = 0.6
    pii_enabled_entities: list[str] = [
        "PERSON",
        "EMAIL_ADDRESS",
        "PHONE_NUMBER",
        "URL",
        "IP_ADDRESS",
        "CREDIT_CARD",
        "IBAN_CODE",
        "US_SSN",
        "IN_PAN",
        "IN_AADHAAR",
    ]
    pii_excluded_entities: list[str] = [
        "LOCATION",
        "DATE_TIME",
        "NRP",
        "ORGANIZATION",
    ]

    @field_validator("max_upload_size_bytes")
    @classmethod
    def validate_max_upload_size(cls, value: int) -> int:
        """Ensure configured maximum upload size is positive."""
        if value <= 0:
            raise ValueError("max_upload_size_bytes must be greater than zero.")
        return value

    @field_validator("pii_confidence_threshold")
    @classmethod
    def validate_pii_confidence_threshold(cls, value: float) -> float:
        """Ensure PII confidence threshold is within [0.0, 1.0]."""
        if not 0.0 <= value <= 1.0:
            raise ValueError("pii_confidence_threshold must be between 0.0 and 1.0.")
        return value

    @field_validator("log_level")
    @classmethod
    def validate_log_level(cls, value: str) -> str:
        """Normalize and validate configured logging level."""
        normalized = value.strip().upper()
        if normalized not in VALID_LOG_LEVELS:
            raise ValueError(
                f"Invalid log_level '{value}'. Expected one of {sorted(VALID_LOG_LEVELS)}."
            )
        return normalized

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="ignore",
        case_sensitive=False,
    )


@lru_cache
def get_settings() -> Settings:
    """Return cached application settings."""
    return Settings()
