"""Tests for anonymized resume artifact storage, atomic writes, and cleanup."""

from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.main import create_app
from backend.models.pii import PIIAnonymizationResult
from backend.services.anonymized_storage_service import (
    get_anonymized_resume,
    save_anonymized_resume,
    validate_resume_id,
)


def _settings_for(tmp_path: Path) -> Settings:
    """Create isolated Settings pointing at tmp_path."""
    return Settings(_env_file=None, upload_dir=str(tmp_path))  # type: ignore[call-arg]


def _make_pdf_bytes(text: str) -> bytes:
    """Build an in-memory PDF with synthetic text."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_save_and_get_anonymized_artifact(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Artifact is stored atomically by UUID and retrieved as PIIAnonymizationResult."""
    settings = _settings_for(tmp_path)
    resume_id = str(uuid.uuid4())
    pii_result = PIIAnonymizationResult(
        anonymized_text="[PERSON]\nEmail: [EMAIL_ADDRESS]\nSkills: Python, FastAPI",
        detected_entity_types=["EMAIL_ADDRESS", "PERSON"],
        detection_count=2,
        original_character_count=68,
        anonymized_character_count=56,
        status="processed",
    )

    with caplog.at_level("INFO"):
        artifact_path = save_anonymized_resume(resume_id, pii_result, settings=settings)

    assert artifact_path == tmp_path / "anonymized" / f"{resume_id}.json"
    assert artifact_path.is_file()
    # No leftover .tmp files
    assert [p.name for p in (tmp_path / "anonymized").iterdir()] == [f"{resume_id}.json"]

    loaded = get_anonymized_resume(resume_id, settings=settings)
    assert loaded == pii_result

    # Anonymized text must not be logged
    assert "Python, FastAPI" not in caplog.text


@pytest.mark.parametrize(
    "bad_id",
    [
        "",
        "   ",
        "not-a-uuid",
        "../../etc/passwd",
        "../1234",
        "3f8a9c2e-1b4d-4e7a-9c12-8b7e6d5c4a3b/extra",
    ],
)
def test_invalid_uuid_rejected(tmp_path: Path, bad_id: str) -> None:
    """Non-UUID and path-traversal identifiers are rejected with 400."""
    settings = _settings_for(tmp_path)

    with pytest.raises(AppException) as exc_info:
        validate_resume_id(bad_id)
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "invalid_resume_id"

    with pytest.raises(AppException) as get_exc:
        get_anonymized_resume(bad_id, settings=settings)
    assert get_exc.value.status_code == 400


def test_missing_artifact_raises_404(tmp_path: Path) -> None:
    """Requesting a valid UUID with no stored artifact raises 404."""
    settings = _settings_for(tmp_path)
    missing_id = str(uuid.uuid4())

    with pytest.raises(AppException) as exc_info:
        get_anonymized_resume(missing_id, settings=settings)

    assert exc_info.value.status_code == 404
    assert exc_info.value.code == "artifact_not_found"


def test_corrupt_json_artifact_raises_422(tmp_path: Path) -> None:
    """Corrupt JSON in an artifact file raises 422 corrupted_artifact."""
    settings = _settings_for(tmp_path)
    resume_id = str(uuid.uuid4())
    anonymized_dir = tmp_path / "anonymized"
    anonymized_dir.mkdir(parents=True, exist_ok=True)
    (anonymized_dir / f"{resume_id}.json").write_text("{not valid json", encoding="utf-8")

    with pytest.raises(AppException) as exc_info:
        get_anonymized_resume(resume_id, settings=settings)

    assert exc_info.value.status_code == 422
    assert exc_info.value.code == "corrupted_artifact"


def test_atomic_write_cleans_up_temp_file_on_replace_failure(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If os.replace fails during atomic write, no target or .tmp file remains."""
    settings = _settings_for(tmp_path)
    resume_id = str(uuid.uuid4())
    pii_result = PIIAnonymizationResult(
        anonymized_text="[PERSON]\nSkills: Python",
        detected_entity_types=["PERSON"],
        detection_count=1,
        original_character_count=25,
        anonymized_character_count=23,
        status="processed",
    )

    def failing_replace(src: object, dst: object) -> None:
        raise OSError("Simulated disk replace failure")

    monkeypatch.setattr("backend.services.anonymized_storage_service.os.replace", failing_replace)

    with pytest.raises(AppException) as exc_info:
        save_anonymized_resume(resume_id, pii_result, settings=settings)

    assert exc_info.value.status_code == 500
    assert exc_info.value.code == "artifact_write_error"
    assert list((tmp_path / "anonymized").iterdir()) == []


def test_upload_stores_anonymized_artifact_without_raw_pii_and_keeps_response_metadata_only(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    """Uploading a PDF persists an anonymized artifact with no raw PII and returns metadata only."""
    settings = _settings_for(tmp_path)
    client = TestClient(create_app(app_settings=settings))

    raw_name = "Rohan Verma"
    raw_email = "rohan.verma@example.com"
    raw_phone = "+91 9876543210"
    pdf_bytes = _make_pdf_bytes(
        f"{raw_name}\nEmail: {raw_email}\nPhone: {raw_phone}\nPython, FastAPI"
    )

    with caplog.at_level("INFO"):
        response = client.post(
            "/api/v1/resumes/upload",
            files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
        )

    assert response.status_code == 201
    body = response.json()
    resume_id = body["resume_id"]

    # Public upload response stays metadata-only
    assert set(body.keys()) == {
        "success",
        "message",
        "resume_id",
        "file_type",
        "size_bytes",
        "character_count",
    }
    for sensitive in (raw_name, raw_email, raw_phone):
        assert sensitive not in response.text
        assert sensitive not in caplog.text

    # Raw upload exists under uploads/resumes/
    assert (tmp_path / "resumes" / f"{resume_id}.pdf").is_file()

    # Anonymized artifact exists under uploads/anonymized/ and contains no raw PII
    artifact_file = tmp_path / "anonymized" / f"{resume_id}.json"
    assert artifact_file.is_file()
    artifact_raw = artifact_file.read_text(encoding="utf-8")
    for sensitive in (raw_name, raw_email, raw_phone):
        assert sensitive not in artifact_raw

    artifact = get_anonymized_resume(resume_id, settings=settings)
    assert "[EMAIL_ADDRESS]" in artifact.anonymized_text
    assert "[PHONE_NUMBER]" in artifact.anonymized_text
    assert "Python, FastAPI" in artifact.anonymized_text


def test_ingestion_cleans_up_raw_upload_when_artifact_save_fails(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """If saving the anonymized artifact fails, the raw upload is also removed."""
    settings = _settings_for(tmp_path)
    client = TestClient(create_app(app_settings=settings))
    pdf_bytes = _make_pdf_bytes("Rohan Verma\nPython, FastAPI")

    def failing_save(*args: object, **kwargs: object) -> Path:
        raise AppException(
            message="Simulated storage failure",
            status_code=500,
            code="artifact_write_error",
        )

    monkeypatch.setattr(
        "backend.services.resume_ingestion_service.save_anonymized_resume",
        failing_save,
    )

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 500
    assert list((tmp_path / "resumes").iterdir()) == []
    anonymized_dir = tmp_path / "anonymized"
    assert not anonymized_dir.exists() or list(anonymized_dir.iterdir()) == []


def test_cleanup_failure_does_not_mask_original_ingestion_exception(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Cleanup failures are logged safely and never mask the original ingestion error."""
    settings = _settings_for(tmp_path)
    client = TestClient(create_app(app_settings=settings))
    raw_name = "Rohan Verma"
    pdf_bytes = _make_pdf_bytes(f"{raw_name}\nPython, FastAPI")

    def failing_save(*args: object, **kwargs: object) -> Path:
        raise AppException(
            message="Primary ingestion failure",
            status_code=422,
            code="primary_ingestion_error",
        )

    def failing_delete(*args: object, **kwargs: object) -> None:
        raise OSError("Simulated cleanup failure")

    monkeypatch.setattr(
        "backend.services.resume_ingestion_service.save_anonymized_resume",
        failing_save,
    )
    monkeypatch.setattr(
        "backend.services.resume_ingestion_service.delete_anonymized_resume",
        failing_delete,
    )

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )

    # Original 422 exception is preserved, not masked by OSError from cleanup
    assert response.status_code == 422
    assert response.json()["error"]["code"] == "primary_ingestion_error"

    # Raw upload cleanup still ran independently
    assert list((tmp_path / "resumes").iterdir()) == []

    # Cleanup failure logged with exception type and resume_id, never raw PII
    log_output = capsys.readouterr().out
    assert "OSError" in log_output
    assert "resume_id=" in log_output
    assert raw_name not in log_output

