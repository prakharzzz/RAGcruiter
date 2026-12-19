"""API v1 router aggregating versioned endpoint modules."""

from fastapi import APIRouter

from backend.api.v1.endpoints import health, job_descriptions, matching, resumes

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(resumes.router, prefix="/resumes", tags=["Resumes"])
api_router.include_router(
    job_descriptions.router,
    prefix="/job-descriptions",
    tags=["Job Descriptions"],
)
api_router.include_router(
    matching.router,
    prefix="/matching",
    tags=["Matching"],
)
