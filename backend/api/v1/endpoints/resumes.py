"""Resume upload and ingestion endpoints."""

from fastapi import APIRouter, Depends, File, UploadFile, status

from backend.core.config import Settings, get_settings
from backend.models.resume import ResumeUploadResponse
from backend.services.resume_ingestion_service import ingest_resume

router = APIRouter()


@router.post(
    "/upload",
    response_model=ResumeUploadResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and extract text from a resume (PDF or DOCX)",
)
async def upload_resume(
    file: UploadFile = File(...),
    settings: Settings = Depends(get_settings),
) -> ResumeUploadResponse:
    """Accept a PDF or DOCX resume, validate and store it, and return extracted text."""
    return await ingest_resume(file=file, settings=settings)
