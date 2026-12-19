"""Resume upload, ingestion, and structured extraction endpoints."""

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.models.resume import Resume, ResumeUploadResponse
from backend.services.resume_extraction_service import (
    ResumeExtractionProvider,
    extract_structured_resume_by_id,
)
from backend.services.resume_ingestion_service import ingest_resume

router = APIRouter()


def get_resume_extraction_provider() -> ResumeExtractionProvider | None:
    """Optional FastAPI dependency hook for injecting a resume extraction provider in tests."""
    return None


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a resume (PDF or DOCX)",
)
async def upload_resume(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> ResumeUploadResponse:
    """Accept a PDF or DOCX resume, validate and process it, and return safe metadata."""
    return await ingest_resume(file=file, settings=settings)


@router.post(
    "/{resume_id}/extract",
    response_model=Resume,
    status_code=status.HTTP_200_OK,
    summary="Extract (or return cached) structured data from an anonymized resume",
)
def extract_resume(
    resume_id: str,
    settings: Settings = Depends(get_settings),
    extraction_provider: ResumeExtractionProvider | None = Depends(
        get_resume_extraction_provider
    ),
) -> Resume:
    """Return cached structured Resume or extract exclusively from its anonymized artifact."""
    return extract_structured_resume_by_id(
        resume_id=resume_id,
        settings=settings,
        provider=extraction_provider,
    )
