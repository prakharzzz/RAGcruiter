"""FastAPI application entrypoint for RAGcruiter."""

from fastapi import Depends, FastAPI

from backend.api.v1.router import api_router
from backend.core.config import Settings, get_settings
from backend.core.exceptions import register_exception_handlers
from backend.core.logging import configure_logging, get_logger
from backend.models.common import HealthResponse, RootResponse
from backend.services.health_service import get_health_status, get_root_info


def create_app(app_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    resolved_settings = app_settings or get_settings()
    configure_logging(resolved_settings.log_level)
    logger = get_logger(__name__)

    application = FastAPI(
        title=resolved_settings.app_name,
        version=resolved_settings.app_version,
        description="AI-powered recruitment assistant backend.",
        docs_url="/docs",
        redoc_url="/redoc",
        openapi_url="/openapi.json",
    )

    if app_settings is not None:
        application.dependency_overrides[get_settings] = lambda: app_settings

    register_exception_handlers(application)
    application.include_router(api_router, prefix=resolved_settings.api_v1_prefix)

    @application.get("/", response_model=RootResponse, tags=["Root"])
    def read_root(
        settings: Settings = Depends(get_settings),
    ) -> RootResponse:
        """Return basic service metadata."""
        return get_root_info(settings)

    @application.get("/health", response_model=HealthResponse, tags=["Health"])
    def health_check(
        settings: Settings = Depends(get_settings),
    ) -> HealthResponse:
        """Return service health status."""
        return get_health_status(settings)

    logger.info(
        "Initialized %s v%s in %s environment",
        resolved_settings.app_name,
        resolved_settings.app_version,
        resolved_settings.app_env,
    )
    return application


app = create_app()
