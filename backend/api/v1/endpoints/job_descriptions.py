"""Job description upload, extraction, and retrieval endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.models.job_description import (
    JobDescription,
    JobDescriptionDetailResponse,
    JobDescriptionUploadResponse,
)
from backend.rag.embeddings import EmbeddingProvider
from backend.services.jd_extraction_service import (
    JDExtractionProvider,
    extract_structured_jd_by_id,
)
from backend.services.jd_ingestion_service import ingest_job_description
from backend.services.jd_storage_service import get_job_description

router = APIRouter()


def get_jd_embedding_provider() -> EmbeddingProvider | None:
    """Optional FastAPI dependency hook for injecting an embedding provider in tests."""
    return None


def get_jd_extraction_provider() -> JDExtractionProvider | None:
    """Optional FastAPI dependency hook for injecting an LLM extraction provider in tests."""
    return None


@router.post(
    "/upload",
    response_model=JobDescriptionUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a job description (PDF, DOCX, or TXT)",
)
async def upload_job_description(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
    embedding_provider: EmbeddingProvider | None = Depends(get_jd_embedding_provider),
) -> JobDescriptionUploadResponse:
    """Accept a PDF, DOCX, or TXT job description, redact contact PII, store, and index it."""
    return await ingest_job_description(
        upload=file,
        settings=settings,
        embedding_provider=embedding_provider,
    )


@router.post(
    "/{jd_id}/extract",
    response_model=JobDescription,
    status_code=status.HTTP_200_OK,
    summary="Extract structured requirements from an uploaded job description",
)
def extract_job_description(
    jd_id: str,
    settings: Settings = Depends(get_settings),
    extraction_provider: JDExtractionProvider | None = Depends(get_jd_extraction_provider),
) -> JobDescription:
    """Run structured LLM extraction on the stored processed JD and persist the result."""
    return extract_structured_jd_by_id(
        jd_id=jd_id,
        settings=settings,
        provider=extraction_provider,
    )


@router.get(
    "/{jd_id}",
    response_model=JobDescriptionDetailResponse,
    status_code=status.HTTP_200_OK,
    summary="Get job description metadata and extracted requirements",
)
def read_job_description(
    jd_id: str,
    settings: Settings = Depends(get_settings),
) -> JobDescriptionDetailResponse:
    """Return safe job description metadata and structured extraction without raw text or paths."""
    stored = get_job_description(jd_id=jd_id, settings=settings)
    return JobDescriptionDetailResponse(
        success=True,
        job_description_id=stored.job_description_id,
        file_type=stored.file_type,
        size_bytes=stored.size_bytes,
        character_count=stored.character_count,
        extracted=stored.extracted,
    )
