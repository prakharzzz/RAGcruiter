"""Tests for application configuration and test-time overrides."""

import pytest
from fastapi.testclient import TestClient
from pydantic import ValidationError

from backend.core.config import Settings, get_settings
from backend.main import create_app


def test_settings_defaults() -> None:
    """Settings expose expected default values when no overrides are set."""
    settings = Settings(_env_file=None)  # type: ignore[call-arg]
    assert settings.app_name == "RAGcruiter"
    assert settings.app_env == "development"
    assert settings.log_level == "INFO"
    assert settings.api_v1_prefix == "/api/v1"
    assert settings.groq_api_key is None
    assert settings.openrouter_api_key is None


def test_settings_env_override(monkeypatch: pytest.MonkeyPatch) -> None:
    """Environment variables override Settings values and refresh via cache_clear."""
    monkeypatch.setenv("APP_ENV", "staging")
    monkeypatch.setenv("LOG_LEVEL", "debug")
    get_settings.cache_clear()

    try:
        settings = get_settings()
        assert settings.app_env == "staging"
        assert settings.log_level == "DEBUG"
    finally:
        get_settings.cache_clear()


def test_invalid_log_level_raises_validation_error() -> None:
    """Invalid LOG_LEVEL values fail validation cleanly."""
    with pytest.raises(ValidationError):
        Settings(_env_file=None, log_level="VERBOSE")  # type: ignore[call-arg]


def test_dependency_override_in_app() -> None:
    """Settings can be overridden cleanly per-app in tests."""
    custom_settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        app_name="RAGcruiter-Test",
        app_env="testing",
        app_version="9.9.9",
    )
    test_app = create_app(app_settings=custom_settings)
    client = TestClient(test_app)

    root_res = client.get("/")
    assert root_res.status_code == 200
    assert root_res.json()["name"] == "RAGcruiter-Test"
    assert root_res.json()["version"] == "9.9.9"

    health_res = client.get("/api/v1/health")
    assert health_res.status_code == 200
    assert health_res.json()["environment"] == "testing"
    assert health_res.json()["version"] == "9.9.9"
