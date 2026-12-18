"""Pydantic schemas for resume ingestion endpoints."""

from typing import Literal
from pydantic import BaseModel, Field


class ResumeUploadResponse(BaseModel):
    """Response returned after a resume is validated, stored, and parsed."""

    success: bool = True
    resume_id: str = Field(..., description="Generated UUID identifier for the resume.")
    stored_filename: str = Field(
        ..., description="UUID-based filename stored on disk."
    )
    file_type: Literal["pdf", "docx"] = Field(
        ..., description="Validated document format."
    )
    size_bytes: int = Field(..., ge=1, description="Uploaded file size in bytes.")
    character_count: int = Field(
        ..., ge=1, description="Length of extracted usable text in characters."
    )
    extracted_text: str = Field(..., description="Plain text extracted from document.")
