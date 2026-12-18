"""Versioned health check endpoint."""

from fastapi import APIRouter, Depends

from backend.core.config import Settings, get_settings
from backend.models.common import HealthResponse
from backend.services.health_service import get_health_status

router = APIRouter()


@router.get("/health", response_model=HealthResponse, tags=["Health"])
def health_check_v1(settings: Settings = Depends(get_settings)) -> HealthResponse:
    """Return service health status for API v1."""
    return get_health_status(settings)
