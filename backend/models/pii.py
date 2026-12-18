"""Pydantic schemas for PII detection and anonymization results."""

from typing import Literal
from pydantic import BaseModel, Field


class PIIDetection(BaseModel):
    """Metadata for a single detected PII span (never stores raw sensitive text)."""

    entity_type: str = Field(..., description="Presidio entity type identifier.")
    start: int = Field(..., ge=0, description="Start character offset in source text.")
    end: int = Field(..., ge=0, description="End character offset in source text.")
    score: float = Field(..., ge=0.0, le=1.0, description="Detection confidence score.")


class PIIAnonymizationResult(BaseModel):
    """Structured result returned by resume PII processing."""

    anonymized_text: str = Field(
        ..., description="Text with detected PII replaced by safe placeholders."
    )
    detected_entity_types: list[str] = Field(
        default_factory=list,
        description="Sorted unique list of detected PII entity types.",
    )
    detection_count: int = Field(
        ..., ge=0, description="Total number of anonymized PII detections."
    )
    original_character_count: int = Field(
        ..., ge=0, description="Character count of the original input text."
    )
    anonymized_character_count: int = Field(
        ..., ge=0, description="Character count of the anonymized output text."
    )
    status: Literal["processed", "no_pii_detected", "empty_input"] = Field(
        ..., description="Outcome status of PII processing."
    )
