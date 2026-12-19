"""Pydantic schemas for resume ingestion and structured resume extraction."""

from typing import Any, Literal
from pydantic import BaseModel, ConfigDict, Field, field_validator


class ResumeUploadResponse(BaseModel):
    """Response returned after a resume is validated, stored, and processed."""

    success: bool = True
    message: str = Field(
        default="Resume uploaded and processed successfully.",
        description="Human-readable ingestion status message.",
    )
    resume_id: str = Field(..., description="Generated UUID identifier for the resume.")
    file_type: Literal["pdf", "docx"] = Field(
        ..., description="Validated document format."
    )
    size_bytes: int = Field(..., ge=1, description="Uploaded file size in bytes.")
    character_count: int = Field(
        ..., ge=1, description="Length of extracted usable text in characters."
    )


def _coerce_none_to_list(value: Any) -> Any:
    """Normalize null list fields from LLM output into empty lists."""
    return [] if value is None else value


class Education(BaseModel):
    """Structured educational background entry."""

    model_config = ConfigDict(extra="forbid")

    institution: str | None = None
    degree: str | None = None
    field_of_study: str | None = None
    start_year: int | None = Field(default=None, ge=1900, le=2100)
    end_year: int | None = Field(default=None, ge=1900, le=2100)
    grade: str | None = None


class WorkExperience(BaseModel):
    """Structured professional experience entry."""

    model_config = ConfigDict(extra="forbid")

    company: str | None = None
    job_title: str | None = None
    start_date: str | None = None
    end_date: str | None = None
    responsibilities: list[str] = Field(default_factory=list)
    technologies: list[str] = Field(default_factory=list)

    @field_validator("responsibilities", "technologies", mode="before")
    @classmethod
    def normalize_lists(cls, value: Any) -> Any:
        """Convert null values to empty lists."""
        return _coerce_none_to_list(value)


class Project(BaseModel):
    """Structured project entry."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    description: str | None = None
    technologies: list[str] = Field(default_factory=list)
    role: str | None = None

    @field_validator("technologies", mode="before")
    @classmethod
    def normalize_technologies(cls, value: Any) -> Any:
        """Convert null values to empty lists."""
        return _coerce_none_to_list(value)


class Certification(BaseModel):
    """Structured certification entry."""

    model_config = ConfigDict(extra="forbid")

    name: str | None = None
    issuing_organization: str | None = None
    issue_date: str | None = None


class Resume(BaseModel):
    """Structured resume representation extracted from anonymized resume text."""

    model_config = ConfigDict(extra="forbid")

    resume_id: str | None = None
    full_name: str | None = None
    email: str | None = None
    phone: str | None = None
    professional_summary: str | None = None
    total_experience_years: float | None = Field(default=None, ge=0.0, le=80.0)
    skills: list[str] = Field(default_factory=list)
    education: list[Education] = Field(default_factory=list)
    work_experience: list[WorkExperience] = Field(default_factory=list)
    projects: list[Project] = Field(default_factory=list)
    certifications: list[Certification] = Field(default_factory=list)
    languages: list[str] = Field(default_factory=list)

    @field_validator("total_experience_years", mode="before")
    @classmethod
    def reject_boolean_experience_years(cls, value: Any) -> Any:
        """Reject boolean values so True/False are not coerced to 1.0/0.0."""
        if isinstance(value, bool):
            raise ValueError("total_experience_years must be a number, not a boolean.")
        return value

    @field_validator(
        "skills",
        "education",
        "work_experience",
        "projects",
        "certifications",
        "languages",
        mode="before",
    )
    @classmethod
    def normalize_collection_fields(cls, value: Any) -> Any:
        """Convert null collection values to empty lists."""
        return _coerce_none_to_list(value)
