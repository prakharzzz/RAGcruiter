"""FastAPI application entrypoint for RAGcruiter."""

from fastapi import FastAPI

from backend.core.config import get_settings

settings = get_settings()

app = FastAPI(
    title=settings.app_name,
    version=settings.app_version,
    description="AI-powered recruitment assistant backend.",
    docs_url="/docs",
    redoc_url="/redoc",
    openapi_url="/openapi.json",
)


@app.get("/", tags=["Root"])
def read_root() -> dict[str, str]:
    """Return basic service metadata."""
    return {
        "name": settings.app_name,
        "version": settings.app_version,
        "status": "running",
        "docs": "/docs",
    }


@app.get("/health", tags=["Health"])
def health_check() -> dict[str, str]:
    """Return service health status."""
    return {
        "status": "healthy",
        "environment": settings.app_env,
    }
