"""API v1 router aggregating versioned endpoint modules."""

from fastapi import APIRouter

from backend.api.v1.endpoints import health, resumes

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(resumes.router, prefix="/resumes", tags=["Resumes"])
