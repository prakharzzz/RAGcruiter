"""Tests for Pydantic-validated structured resume extraction."""

import json
from pathlib import Path
import uuid

import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.models.pii import PIIAnonymizationResult
from backend.models.resume import Resume
from backend.services.anonymized_storage_service import save_anonymized_resume
from backend.services.resume_extraction_service import (
    extract_structured_resume,
    extract_structured_resume_by_id,
    parse_resume_json,
)


class _StubProvider:
    """Deterministic stub provider returning fixed JSON and recording received input."""

    def __init__(self, payload: str) -> None:
        self._payload = payload
        self.received_texts: list[str] = []

    def extract(self, anonymized_text: str) -> str:
        self.received_texts.append(anonymized_text)
        return self._payload


def _settings_for(tmp_path: Path) -> Settings:
    """Create isolated Settings without API keys."""
    return Settings(
        _env_file=None,  # type: ignore[call-arg]
        upload_dir=str(tmp_path),
        groq_api_key=None,
        openrouter_api_key=None,
    )


def test_structured_extraction_valid_full_resume(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Extracts and validates a complete Resume schema from anonymized text."""
    resume_id = str(uuid.uuid4())
    anonymized_text = (
        "[PERSON]\n"
        "Email: [EMAIL_ADDRESS]\n"
        "Phone: [PHONE_NUMBER]\n"
        "Senior Backend Engineer with 5 years of experience in Python and FastAPI."
    )
    stub_json = json.dumps(
        {
            "full_name": None,
            "email": None,
            "phone": None,
            "professional_summary": "Senior Backend Engineer with 5 years of experience.",
            "total_experience_years": 5.0,
            "skills": ["Python", "FastAPI", "PostgreSQL"],
            "education": [
                {
                    "institution": "National Institute of Technology",
                    "degree": "B.Tech",
                    "field_of_study": "Computer Science",
                    "start_year": 2016,
                    "end_year": 2020,
                    "grade": "8.9 CGPA",
                }
            ],
            "work_experience": [
                {
                    "company": "Acme Cloud",
                    "job_title": "Senior Backend Engineer",
                    "start_date": "2021-01",
                    "end_date": "Present",
                    "responsibilities": ["Built REST APIs"],
                    "technologies": ["Python", "FastAPI"],
                }
            ],
            "projects": [
                {
                    "name": "DocParser",
                    "description": "Document ingestion service",
                    "technologies": ["PyMuPDF"],
                    "role": "Lead Developer",
                }
            ],
            "certifications": [
                {
                    "name": "AWS Solutions Architect",
                    "issuing_organization": "Amazon Web Services",
                    "issue_date": "2023-05",
                }
            ],
            "languages": ["English", "Hindi"],
        }
    )

    provider = _StubProvider(stub_json)
    with caplog.at_level("INFO"):
        resume = extract_structured_resume(
            anonymized_text=anonymized_text,
            resume_id=resume_id,
            settings=_settings_for(tmp_path),
            provider=provider,
        )

    assert isinstance(resume, Resume)
    assert resume.resume_id == resume_id
    assert resume.full_name is None
    assert resume.email is None
    assert resume.phone is None
    assert resume.total_experience_years == 5.0
    assert resume.skills == ["Python", "FastAPI", "PostgreSQL"]
    assert len(resume.education) == 1
    assert resume.education[0].degree == "B.Tech"
    assert len(resume.work_experience) == 1
    assert resume.work_experience[0].job_title == "Senior Backend Engineer"
    assert len(resume.projects) == 1
    assert len(resume.certifications) == 1
    assert resume.languages == ["English", "Hindi"]

    # Logs must not include resume text
    assert "Senior Backend Engineer" not in caplog.text


def test_missing_fields_and_null_lists_handled_gracefully() -> None:
    """Incomplete model output with null collections validates cleanly without fabrication."""
    incomplete_json = json.dumps(
        {
            "skills": None,
            "education": None,
            "work_experience": [
                {
                    "company": "Example Corp",
                    "job_title": "Developer",
                    "responsibilities": None,
                    "technologies": None,
                }
            ],
            "projects": None,
            "certifications": None,
            "languages": None,
        }
    )
    provider = _StubProvider(f"```json\n{incomplete_json}\n```")

    resume = extract_structured_resume(
        anonymized_text="[PERSON]\nDeveloper at Example Corp",
        provider=provider,
    )

    assert resume.full_name is None
    assert resume.skills == []
    assert resume.education == []
    assert len(resume.work_experience) == 1
    assert resume.work_experience[0].responsibilities == []
    assert resume.work_experience[0].technologies == []
    assert resume.projects == []
    assert resume.certifications == []
    assert resume.languages == []


@pytest.mark.parametrize(
    "bad_output",
    [
        "",
        "   ",
        "not valid json at all",
        '["a", "list", "not", "an", "object"]',
        json.dumps({"total_experience_years": -3}),
        json.dumps({"education": [{"start_year": 1750}]}),
    ],
)
def test_invalid_extraction_output_raises_422(bad_output: str) -> None:
    """Malformed JSON or schema-invalid output raises 422 invalid_extraction_output."""
    with pytest.raises(AppException) as exc_info:
        parse_resume_json(bad_output)

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "invalid_extraction_output"


def test_empty_anonymized_text_rejected(tmp_path: Path) -> None:
    """Empty or whitespace anonymized text raises 400 empty_input."""
    provider = _StubProvider("{}")
    with pytest.raises(AppException) as exc_info:
        extract_structured_resume(
            anonymized_text="   ",
            settings=_settings_for(tmp_path),
            provider=provider,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "empty_input"
    assert provider.received_texts == []


def test_unconfigured_llm_provider_raises_503(tmp_path: Path) -> None:
    """Calling default hosted provider without API keys raises 503 cleanly."""
    with pytest.raises(AppException) as exc_info:
        extract_structured_resume(
            anonymized_text="[PERSON]\nSkills: Python",
            settings=_settings_for(tmp_path),
        )

    assert exc_info.value.status_code == 503
    assert exc_info.value.code == "llm_provider_unconfigured"


def test_extract_structured_resume_by_id_uses_stored_anonymized_text(
    tmp_path: Path,
) -> None:
    """extract_structured_resume_by_id loads stored artifact and passes anonymized text."""
    settings = _settings_for(tmp_path)
    resume_id = str(uuid.uuid4())
    artifact = PIIAnonymizationResult(
        anonymized_text="[PERSON]\nEmail: [EMAIL_ADDRESS]\nSkills: Python, Docker",
        detected_entity_types=["EMAIL_ADDRESS", "PERSON"],
        detection_count=2,
        original_character_count=62,
        anonymized_character_count=56,
        status="processed",
    )
    save_anonymized_resume(resume_id, artifact, settings=settings)

    provider = _StubProvider(json.dumps({"skills": ["Python", "Docker"]}))
    resume = extract_structured_resume_by_id(
        resume_id=resume_id,
        settings=settings,
        provider=provider,
    )

    assert resume.resume_id == resume_id
    assert resume.skills == ["Python", "Docker"]
    assert provider.received_texts == [artifact.anonymized_text]


def test_masked_personal_fields_forced_to_none_and_resume_id_preserved(
    tmp_path: Path,
) -> None:
    """Provider-guessed PII fields are cleared and app-supplied resume_id is preserved."""
    app_resume_id = str(uuid.uuid4())
    spoofed_resume_id = str(uuid.uuid4())
    provider = _StubProvider(
        json.dumps(
            {
                "resume_id": spoofed_resume_id,
                "full_name": "Guessed Name",
                "email": "guessed@example.com",
                "phone": "+91 9999999999",
                "skills": ["Python", "FastAPI"],
            }
        )
    )

    resume = extract_structured_resume(
        anonymized_text="[PERSON]\n[EMAIL_ADDRESS]\n[PHONE_NUMBER]\nSkills: Python, FastAPI",
        resume_id=app_resume_id,
        settings=_settings_for(tmp_path),
        provider=provider,
    )

    assert resume.resume_id == app_resume_id
    assert resume.full_name is None
    assert resume.email is None
    assert resume.phone is None
    assert resume.skills == ["Python", "FastAPI"]

