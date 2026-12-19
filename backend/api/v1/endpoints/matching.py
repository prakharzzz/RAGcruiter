"""Resume-to-job-description matching endpoints."""

from __future__ import annotations

from fastapi import APIRouter, Depends, status

from backend.core.config import Settings, get_settings
from backend.matching.matching_service import match_resumes_for_job_description
from backend.models.matching import (
    MatchJobDescriptionRequest,
    MatchJobDescriptionResponse,
)
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import EmbeddingProvider
from backend.rag.vector_store import ChromaVectorStore
from backend.services.resume_extraction_service import ResumeExtractionProvider

router = APIRouter()


def get_matching_embedding_provider() -> EmbeddingProvider | None:
    """Optional FastAPI dependency hook for injecting an embedding provider in tests."""
    return None


def get_matching_vector_store() -> ChromaVectorStore | None:
    """Optional FastAPI dependency hook for injecting a Chroma vector store in tests."""
    return None


def get_matching_bm25_store() -> BM25Store | None:
    """Optional FastAPI dependency hook for injecting a BM25 store in tests."""
    return None


def get_matching_resume_extraction_provider() -> ResumeExtractionProvider | None:
    """Optional FastAPI dependency hook for injecting a resume extraction provider in tests."""
    return None


@router.post(
    "/job-descriptions/{jd_id}",
    response_model=MatchJobDescriptionResponse,
    status_code=status.HTTP_200_OK,
    summary="Match anonymized resumes against an extracted job description",
)
def match_job_description(
    jd_id: str,
    payload: MatchJobDescriptionRequest,
    settings: Settings = Depends(get_settings),
    embedding_provider: EmbeddingProvider | None = Depends(
        get_matching_embedding_provider
    ),
    vector_store: ChromaVectorStore | None = Depends(get_matching_vector_store),
    bm25_store: BM25Store | None = Depends(get_matching_bm25_store),
    resume_extraction_provider: ResumeExtractionProvider | None = Depends(
        get_matching_resume_extraction_provider
    ),
) -> MatchJobDescriptionResponse:
    """Retrieve, load cache-first structured resumes, score, and rank candidates."""
    return match_resumes_for_job_description(
        jd_id=jd_id,
        request=payload,
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        bm25_store=bm25_store,
        resume_extraction_provider=resume_extraction_provider,
    )
