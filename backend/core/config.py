"""Application configuration loaded from environment variables."""

from functools import lru_cache
import math
from pydantic import field_validator, model_validator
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
    jd_redact_contact_pii: bool = True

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
    pii_anonymize_employers_and_institutions: bool = True
    pii_anonymize_locations: bool = True

    # Hosted Embeddings & ChromaDB Vector Store
    embedding_provider: str = "jina"
    jina_api_key: str | None = None
    jina_embedding_model: str = "jina-embeddings-v3"
    embedding_dimensions: int = 1024
    embedding_timeout_seconds: float = 20.0
    chunk_size_chars: int = 1200
    chunk_overlap_chars: int = 180
    chroma_persist_dir: str = "uploads/chroma"
    chroma_collection_name: str = "ragcruiter_documents"

    # BM25 (SQLite FTS5) & Hybrid Retrieval
    bm25_persist_dir: str = "uploads/bm25"
    bm25_db_filename: str = "ragcruiter_bm25.sqlite3"
    rrf_k: int = 60
    hybrid_semantic_weight: float = 1.0
    hybrid_bm25_weight: float = 1.0
    hybrid_candidate_pool_size: int = 20
    hybrid_selection_max_pool_size: int = 200
    max_evidence_per_candidate: int = 3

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

    @field_validator("embedding_dimensions")
    @classmethod
    def validate_embedding_dimensions(cls, value: int) -> int:
        """Ensure embedding dimensions are positive."""
        if value <= 0:
            raise ValueError("embedding_dimensions must be greater than zero.")
        return value

    @field_validator("embedding_timeout_seconds")
    @classmethod
    def validate_embedding_timeout(cls, value: float) -> float:
        """Ensure embedding API timeout is positive."""
        if value <= 0:
            raise ValueError("embedding_timeout_seconds must be greater than zero.")
        return value

    @field_validator("chunk_size_chars")
    @classmethod
    def validate_chunk_size(cls, value: int) -> int:
        """Ensure chunk size is positive."""
        if value <= 0:
            raise ValueError("chunk_size_chars must be greater than zero.")
        return value

    @field_validator("chunk_overlap_chars")
    @classmethod
    def validate_chunk_overlap(cls, value: int) -> int:
        """Ensure chunk overlap is non-negative."""
        if value < 0:
            raise ValueError("chunk_overlap_chars must be zero or greater.")
        return value

    @model_validator(mode="after")
    def validate_chunk_overlap_lt_size(self) -> "Settings":
        """Ensure chunk overlap is strictly smaller than chunk size."""
        if self.chunk_overlap_chars >= self.chunk_size_chars:
            raise ValueError(
                "chunk_overlap_chars must be strictly less than chunk_size_chars."
            )
        return self

    @field_validator(
        "rrf_k",
        "hybrid_candidate_pool_size",
        "hybrid_selection_max_pool_size",
        "max_evidence_per_candidate",
    )
    @classmethod
    def validate_positive_hybrid_ints(cls, value: int) -> int:
        """Ensure hybrid retrieval integer parameters are positive."""
        if value <= 0:
            raise ValueError("Hybrid retrieval integer settings must be greater than zero.")
        return value

    @field_validator("hybrid_semantic_weight", "hybrid_bm25_weight")
    @classmethod
    def validate_non_negative_weights(cls, value: float) -> float:
        """Ensure hybrid fusion weights are finite and non-negative."""
        if not math.isfinite(value) or value < 0.0:
            raise ValueError("Hybrid retrieval weights must be finite and >= 0.0.")
        return value

    @model_validator(mode="after")
    def validate_at_least_one_positive_weight(self) -> "Settings":
        """Ensure at least one hybrid retrieval weight is strictly greater than zero."""
        if self.hybrid_semantic_weight <= 0.0 and self.hybrid_bm25_weight <= 0.0:
            raise ValueError(
                "At least one of hybrid_semantic_weight or hybrid_bm25_weight must be > 0."
            )
        return self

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
