"""Tests for PII anonymization, skill/experience preservation, and ingestion hook."""

from io import BytesIO
from pathlib import Path

from fastapi import UploadFile
import pymupdf
import pytest

from backend.core.config import Settings
from backend.services.pii_anonymization_service import anonymize_pii, process_resume_pii
from backend.services.resume_ingestion_service import ingest_resume_with_pii


def _default_settings(**overrides: object) -> Settings:
    """Create isolated Settings for PII anonymization tests."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_anonymize_synthetic_resume_preserves_skills_and_experience() -> None:
    """Anonymizes PII placeholders while keeping skills, job titles, and experience."""
    resume_text = (
        "Rohan Verma\n"
        "Email: rohan.verma@example.com\n"
        "Phone: +91 9876543210\n"
        "Senior Backend Engineer (2021 - 2025) in Bengaluru\n"
        "Skills: Python, Java, FastAPI, PostgreSQL, Docker\n"
        "Experience: Designed microservices handling 1500000 requests/day."
    )

    result = process_resume_pii(resume_text, settings=_default_settings())

    assert result.status == "processed"
    assert result.detection_count >= 3
    assert "PERSON" in result.detected_entity_types
    assert "EMAIL_ADDRESS" in result.detected_entity_types
    assert "PHONE_NUMBER" in result.detected_entity_types
    assert "LOCATION" not in result.detected_entity_types

    # Raw PII removed
    assert "Rohan Verma" not in result.anonymized_text
    assert "rohan.verma@example.com" not in result.anonymized_text
    assert "9876543210" not in result.anonymized_text

    # Placeholders present
    assert "[PERSON]" in result.anonymized_text
    assert "[EMAIL_ADDRESS]" in result.anonymized_text
    assert "[PHONE_NUMBER]" in result.anonymized_text

    # Technical skills, job title, location, and experience preserved
    for preserved in (
        "Senior Backend Engineer",
        "Bengaluru",
        "Python",
        "Java",
        "FastAPI",
        "PostgreSQL",
        "Docker",
        "Designed microservices",
    ):
        assert preserved in result.anonymized_text

    assert result.original_character_count == len(resume_text)
    assert result.anonymized_character_count == len(result.anonymized_text)


def test_anonymize_empty_and_whitespace_inputs() -> None:
    """Empty and whitespace-only inputs return empty_input status."""
    settings = _default_settings()

    empty_res = process_resume_pii("", settings=settings)
    assert empty_res.status == "empty_input"
    assert empty_res.detection_count == 0
    assert empty_res.anonymized_text == ""

    ws_res = process_resume_pii("   \n  ", settings=settings)
    assert ws_res.status == "empty_input"
    assert ws_res.detection_count == 0


def test_anonymize_no_pii_detected() -> None:
    """Text with only technical skills returns no_pii_detected and unchanged text."""
    text = "Skills: Python, FastAPI, PostgreSQL, Docker, Kubernetes"
    result = process_resume_pii(text, settings=_default_settings())

    assert result.status == "no_pii_detected"
    assert result.detection_count == 0
    assert result.detected_entity_types == []
    assert result.anonymized_text == text
    assert anonymize_pii(text, settings=_default_settings()) == text


def test_no_sensitive_values_in_anonymization_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Anonymization logs never contain raw PII values."""
    text = "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 9876543210"
    with caplog.at_level("INFO"):
        process_resume_pii(text, settings=_default_settings())

    assert "Rohan Verma" not in caplog.text
    assert "rohan.verma@example.com" not in caplog.text
    assert "9876543210" not in caplog.text


@pytest.mark.anyio
async def test_resume_ingestion_integration_with_pii(tmp_path: Path) -> None:
    """ingest_resume_with_pii preserves original file and produces anonymized text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 9876543210\nPython, FastAPI",
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    upload = UploadFile(filename="synthetic_cv.pdf", file=BytesIO(pdf_bytes))
    settings = _default_settings(upload_dir=str(tmp_path))

    response, pii_result = await ingest_resume_with_pii(file=upload, settings=settings)

    assert response.success is True
    assert response.file_type == "pdf"
    assert (tmp_path / "resumes" / f"{response.resume_id}.pdf").is_file()

    assert pii_result.status == "processed"
    assert "Rohan Verma" not in pii_result.anonymized_text
    assert "rohan.verma@example.com" not in pii_result.anonymized_text
    assert "Python, FastAPI" in pii_result.anonymized_text
