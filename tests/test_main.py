"""Tests for root, health, versioned health, and documentation endpoints."""

from fastapi.testclient import TestClient

from backend.main import app

client = TestClient(app)


def test_read_root() -> None:
    """GET / returns service metadata and status 200."""
    response = client.get("/")
    assert response.status_code == 200
    data = response.json()
    assert data["name"] == "RAGcruiter"
    assert data["status"] == "running"
    assert data["docs"] == "/docs"
    assert "version" in data


def test_health_check() -> None:
    """GET /health returns healthy status and status 200."""
    response = client.get("/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "environment" in data
    assert "version" in data


def test_health_check_v1() -> None:
    """GET /api/v1/health returns healthy status and status 200."""
    response = client.get("/api/v1/health")
    assert response.status_code == 200
    data = response.json()
    assert data["status"] == "healthy"
    assert "environment" in data
    assert "version" in data


def test_swagger_docs_enabled() -> None:
    """Swagger UI and OpenAPI schema are accessible."""
    docs_response = client.get("/docs")
    assert docs_response.status_code == 200

    openapi_response = client.get("/openapi.json")
    assert openapi_response.status_code == 200
    schema = openapi_response.json()
    assert schema["info"]["title"] == "RAGcruiter"
    assert "/api/v1/health" in schema["paths"]
