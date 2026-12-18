"""Pydantic schemas for resume ingestion endpoints."""

from typing import Literal
from pydantic import BaseModel, Field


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
