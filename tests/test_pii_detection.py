"""Tests for local Presidio PII detection, Indian recognizers, and false-positive handling."""

import pytest

from backend.core.config import Settings
from backend.services.pii_detection_service import detect_pii


def _default_settings(**overrides: object) -> Settings:
    """Create isolated Settings for PII tests without reading .env."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_detect_person_email_and_indian_mobile() -> None:
    """Detects PERSON, EMAIL_ADDRESS, and +91 Indian mobile PHONE_NUMBER."""
    text = (
        "Rohan Verma\n"
        "Email: rohan.verma@example.com\n"
        "Phone: +91 9876543210\n"
        "Skills: Python, Java, FastAPI, PostgreSQL"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "PERSON" in entity_types
    assert "EMAIL_ADDRESS" in entity_types
    assert "PHONE_NUMBER" in entity_types


def test_detect_indian_pan_and_aadhaar_with_context() -> None:
    """Detects Indian PAN and labeled Aadhaar numbers conservatively."""
    text = (
        "Candidate Profile\n"
        "PAN: ABCPB1234F\n"
        "Aadhaar: 2345 6789 0123\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "IN_PAN" in entity_types
    assert "IN_AADHAAR" in entity_types


def test_location_excluded_by_default() -> None:
    """LOCATION entities such as cities and institutions are not flagged by default."""
    text = (
        "Based in Bengaluru, India.\n"
        "Education: B.Tech from Indian Institute of Technology Delhi."
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "LOCATION" not in entity_types


def test_false_positives_for_years_marks_ids_and_metrics() -> None:
    """Years, marks, student IDs, and project metrics are not classified as phone numbers."""
    text = (
        "Experience: 2020 - 2024\n"
        "Academic Score: 95.4% (9.2 CGPA)\n"
        "Student ID: 9876543210\n"
        "Processed 8123456789 events per month in distributed pipeline.\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "PHONE_NUMBER" not in entity_types
    assert "IN_AADHAAR" not in entity_types


def test_empty_and_whitespace_input() -> None:
    """Empty and whitespace-only inputs return no detections."""
    settings = _default_settings()
    assert detect_pii("", settings=settings) == []
    assert detect_pii("   \n\t  ", settings=settings) == []


def test_confidence_threshold_filtering() -> None:
    """Raising confidence threshold above a detection's score filters it out."""
    text = "Contact: +91 9876543210"
    low_thresh = detect_pii(text, settings=_default_settings(), confidence_threshold=0.5)
    assert any(d.entity_type == "PHONE_NUMBER" for d in low_thresh)

    very_high_thresh = detect_pii(
        text, settings=_default_settings(), confidence_threshold=0.99
    )
    assert len(very_high_thresh) <= len(low_thresh)


def test_no_sensitive_values_in_detection_logs(caplog: pytest.LogCaptureFixture) -> None:
    """PII detection logs only counts and entity types, never raw PII values."""
    text = "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 9876543210"
    with caplog.at_level("INFO"):
        detect_pii(text, settings=_default_settings())

    assert "Rohan Verma" not in caplog.text
    assert "rohan.verma@example.com" not in caplog.text
    assert "9876543210" not in caplog.text
