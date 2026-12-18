"""Shared Pydantic response and error schemas."""

from typing import Any
from pydantic import BaseModel


class RootResponse(BaseModel):
    """Response schema for the root service metadata endpoint."""

    name: str
    version: str
    status: str
    docs: str


class HealthResponse(BaseModel):
    """Response schema for health check endpoints."""

    status: str
    environment: str
    version: str


class ErrorDetail(BaseModel):
    """Structured error payload returned to API clients."""

    code: str
    message: str
    status_code: int
    details: list[dict[str, Any]] | None = None


class ErrorResponse(BaseModel):
    """Standardized error envelope for all HTTP and unhandled errors."""

    success: bool = False
    error: ErrorDetail
