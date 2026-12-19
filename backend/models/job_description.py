"""Pydantic schemas for job description ingestion, storage, and structured extraction."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator

JDFileType = Literal["pdf", "docx", "txt"]


def _coerce_none_to_list(value: Any) -> Any:
    """Normalize null list fields from LLM output into empty lists."""
    return [] if value is None else value


class JobDescription(BaseModel):
    """Structured job description extracted from processed JD text."""

    model_config = ConfigDict(extra="forbid")

    job_description_id: str | None = None
    job_title: str | None = None
    company_name: str | None = None
    summary: str | None = None
    required_skills: list[str] = Field(default_factory=list)
    preferred_skills: list[str] = Field(default_factory=list)
    required_experience: float | None = Field(default=None, ge=0.0, le=80.0)
    preferred_experience: float | None = Field(default=None, ge=0.0, le=80.0)
    education_requirements: list[str] = Field(default_factory=list)
    responsibilities: list[str] = Field(default_factory=list)
    required_qualifications: list[str] = Field(default_factory=list)
    preferred_qualifications: list[str] = Field(default_factory=list)
    technical_skills: list[str] = Field(default_factory=list)
    soft_skills: list[str] = Field(default_factory=list)

    @field_validator("required_experience", "preferred_experience", mode="before")
    @classmethod
    def reject_boolean_experience(cls, value: Any) -> Any:
        """Reject boolean values so True/False are not coerced to 1.0/0.0."""
        if isinstance(value, bool):
            raise ValueError("Experience value must be a number, not a boolean.")
        return value

    @field_validator(
        "required_skills",
        "preferred_skills",
        "education_requirements",
        "responsibilities",
        "required_qualifications",
        "preferred_qualifications",
        "technical_skills",
        "soft_skills",
        mode="before",
    )
    @classmethod
    def normalize_collection_fields(cls, value: Any) -> Any:
        """Convert null collection values to empty lists."""
        return _coerce_none_to_list(value)


class JobDescriptionUploadResponse(BaseModel):
    """Metadata-only response returned after a job description upload."""

    success: bool = True
    message: str = Field(
        default="Job description uploaded and processed successfully.",
        description="Human-readable ingestion status message.",
    )
    job_description_id: str = Field(
        ..., description="Generated UUID identifier for the job description."
    )
    file_type: JDFileType = Field(..., description="Validated document format.")
    size_bytes: int = Field(..., ge=1, description="Uploaded file size in bytes.")
    character_count: int = Field(
        ..., ge=1, description="Length of processed text in characters."
    )


class StoredJobDescription(BaseModel):
    """Internal persisted JD artifact stored under uploads/processed_jds/."""

    job_description_id: str
    file_type: JDFileType
    size_bytes: int = Field(..., ge=1)
    character_count: int = Field(..., ge=1)
    processed_text: str = Field(..., min_length=1)
    redacted_entity_types: list[str] = Field(default_factory=list)
    redaction_count: int = Field(default=0, ge=0)
    extracted: JobDescription | None = None


class JobDescriptionDetailResponse(BaseModel):
    """Public metadata and structured JD response without raw text or internal paths."""

    success: bool = True
    job_description_id: str
    file_type: JDFileType
    size_bytes: int = Field(..., ge=1)
    character_count: int = Field(..., ge=1)
    extracted: JobDescription | None = None
