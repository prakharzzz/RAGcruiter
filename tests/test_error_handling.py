"""Tests for centralized HTTP, validation, and unhandled error responses."""

from fastapi import status
from fastapi.testclient import TestClient

from backend.core.exceptions import AppException
from backend.main import create_app


def _build_test_app_with_error_routes() -> TestClient:
    """Create an isolated app instance with test-only routes that raise errors."""
    test_app = create_app()

    @test_app.get("/_test/app-error")
    def raise_app_error() -> None:
        raise AppException(
            message="Controlled domain error.",
            status_code=status.HTTP_409_CONFLICT,
            code="duplicate_resource",
        )

    @test_app.get("/_test/validation/{item_id}")
    def validation_route(item_id: int) -> dict[str, int]:
        return {"item_id": item_id}

    @test_app.get("/_test/unhandled")
    def raise_unhandled() -> None:
        raise RuntimeError("secret_db_password=super_secret_value")

    return TestClient(test_app, raise_server_exceptions=False)


def test_not_found_returns_standard_error_envelope() -> None:
    """Unknown routes return 404 with the standard JSON error envelope."""
    client = TestClient(create_app())
    response = client.get("/api/v1/does-not-exist")

    assert response.status_code == 404
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "not_found"
    assert body["error"]["status_code"] == 404
    assert body["error"]["message"] == "Not Found"


def test_method_not_allowed_returns_standard_error_envelope() -> None:
    """Unsupported HTTP methods return 405 with the standard JSON error envelope."""
    client = TestClient(create_app())
    response = client.post("/api/v1/health")

    assert response.status_code == 405
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "method_not_allowed"
    assert body["error"]["status_code"] == 405


def test_app_exception_returns_controlled_error() -> None:
    """AppException returns its configured status, code, and message."""
    client = _build_test_app_with_error_routes()
    response = client.get("/_test/app-error")

    assert response.status_code == 409
    body = response.json()
    assert body == {
        "success": False,
        "error": {
            "code": "duplicate_resource",
            "message": "Controlled domain error.",
            "status_code": 409,
            "details": None,
        },
    }


def test_validation_error_returns_422_envelope() -> None:
    """Invalid path/query parameters return 422 with sanitized field details."""
    client = _build_test_app_with_error_routes()
    response = client.get("/_test/validation/not-an-int")

    assert response.status_code == 422
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "validation_error"
    assert body["error"]["status_code"] == 422
    assert isinstance(body["error"]["details"], list)
    assert len(body["error"]["details"]) == 1
    assert body["error"]["details"][0]["location"] == "path.item_id"


def test_unhandled_exception_does_not_leak_internal_details() -> None:
    """Unhandled exceptions return generic 500 without exposing internal messages."""
    client = _build_test_app_with_error_routes()
    response = client.get("/_test/unhandled")

    assert response.status_code == 500
    body = response.json()
    assert body == {
        "success": False,
        "error": {
            "code": "internal_server_error",
            "message": "An unexpected internal error occurred.",
            "status_code": 500,
            "details": None,
        },
    }
    assert "super_secret_value" not in response.text
    assert "RuntimeError" not in response.text
