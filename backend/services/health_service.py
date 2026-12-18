"""Service helpers for root metadata and health status."""

from backend.core.config import Settings
from backend.models.common import HealthResponse, RootResponse


def get_root_info(settings: Settings) -> RootResponse:
    """Build service metadata for the root endpoint."""
    return RootResponse(
        name=settings.app_name,
        version=settings.app_version,
        status="running",
        docs="/docs",
    )


def get_health_status(settings: Settings) -> HealthResponse:
    """Build health check status from application settings."""
    return HealthResponse(
        status="healthy",
        environment=settings.app_env,
        version=settings.app_version,
    )
