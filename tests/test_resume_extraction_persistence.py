"""Tests for structured resume persistence, caching, locking, and API extraction."""

from __future__ import annotations

import json
import os
import threading
import uuid
from pathlib import Path
from types import SimpleNamespace

import httpx
import pytest
from fastapi.testclient import TestClient
from openai import APIConnectionError
from pydantic import ValidationError

from backend.api.v1.endpoints.resumes import get_resume_extraction_provider
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.main import app
from backend.models.pii import PIIAnonymizationResult
from backend.models.resume import (
    Certification,
    Education,
    Project,
    Resume,
    WorkExperience,
)
from backend.services.anonymized_storage_service import save_anonymized_resume
from backend.services.resume_extraction_service import (
    _RESUME_EXTRACT_LOCKS,
    HostedLLMExtractionProvider,
    extract_structured_resume_by_id,
)
from backend.services.resume_storage_service import (
    delete_structured_resume,
    get_structured_resume,
    save_structured_resume,
    update_structured_resume,
)


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "upload_dir": str(tmp_path / "uploads"),
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _seed_anonymized_resume(
    settings: Settings,
    resume_id: str,
    anonymized_text: str = (
        "[PERSON]\nEmail: [EMAIL_ADDRESS]\nPhone: [PHONE_NUMBER]\n"
        "Skills: Python, FastAPI, PostgreSQL\n"
        "Experience: 4 years building backend APIs.\n"
    ),
) -> None:
    save_anonymized_resume(
        resume_id=resume_id,
        pii_result=PIIAnonymizationResult(
            anonymized_text=anonymized_text,
            detected_entity_types=["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"],
            detection_count=3,
            original_character_count=len(anonymized_text) + 30,
            anonymized_character_count=len(anonymized_text),
            status="processed",
        ),
        settings=settings,
    )


class CountingResumeProvider:
    def __init__(self, payload: dict) -> None:
        self._payload = payload
        self.call_count = 0
        self.seen_inputs: list[str] = []

    def extract(self, anonymized_text: str) -> str:
        self.call_count += 1
        self.seen_inputs.append(anonymized_text)
        return json.dumps(self._payload)


def test_structured_resume_storage_crud_and_privacy(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())
    raw_resume = Resume(
        resume_id="wrong-id",
        full_name="Synthetic Candidate",
        email="synthetic@example.com",
        phone="+91 98765 43210",
        skills=["Python", "FastAPI"],
        total_experience_years=4.0,
    )

    saved = save_structured_resume(resume_id, raw_resume, settings=settings)
    assert saved.resume_id == resume_id
    assert saved.full_name is None
    assert saved.email is None
    assert saved.phone is None

    artifact_path = Path(settings.upload_dir) / "processed_resumes" / f"{resume_id}.json"
    assert artifact_path.is_file()

    # Duplicate save rejected
    with pytest.raises(AppException) as dup_exc:
        save_structured_resume(resume_id, saved, settings=settings)
    assert dup_exc.value.status_code == 409
    assert dup_exc.value.code == "processed_resume_already_exists"

    # Tamper with PII fields on disk -> get_structured_resume still enforces None
    tampered = json.loads(artifact_path.read_text(encoding="utf-8"))
    tampered["full_name"] = "Injected Name"
    tampered["email"] = "injected@example.com"
    tampered["phone"] = "+91 99999 00000"
    artifact_path.write_text(json.dumps(tampered), encoding="utf-8")

    loaded = get_structured_resume(resume_id, settings=settings)
    assert loaded.resume_id == resume_id
    assert loaded.full_name is None
    assert loaded.email is None
    assert loaded.phone is None
    assert loaded.skills == ["Python", "FastAPI"]

    # Update existing
    updated = update_structured_resume(
        resume_id,
        loaded.model_copy(update={"skills": ["Python", "FastAPI", "PostgreSQL"]}),
        settings=settings,
    )
    assert updated.skills == ["Python", "FastAPI", "PostgreSQL"]

    # Delete
    assert delete_structured_resume(resume_id, settings=settings) is True
    assert delete_structured_resume(resume_id, settings=settings) is False

    with pytest.raises(AppException) as missing_exc:
        get_structured_resume(resume_id, settings=settings)
    assert missing_exc.value.status_code == 404
    assert missing_exc.value.code == "processed_resume_not_found"

    # Path traversal / invalid UUID rejected
    for bad_id in ["../evil", "not-a-uuid", ""]:
        with pytest.raises(AppException) as bad_exc:
            get_structured_resume(bad_id, settings=settings)
        assert bad_exc.value.status_code == 400
        assert bad_exc.value.code == "invalid_resume_id"


def test_extract_by_id_persists_caches_and_isolates_raw_pii(tmp_path: Path, caplog) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())

    # Write a synthetic raw resume containing PII to ensure extraction NEVER reads it.
    raw_dir = Path(settings.upload_dir) / "resumes"
    raw_dir.mkdir(parents=True, exist_ok=True)
    (raw_dir / f"{resume_id}.pdf").write_bytes(
        b"%PDF-1.4\nAarav Mehta aarav.mehta@secret.com +91 98765 43210"
    )
    _seed_anonymized_resume(settings, resume_id)

    provider = CountingResumeProvider(
        {
            "resume_id": "forged-id",
            "full_name": "Guessed Name",
            "email": "guessed@example.com",
            "phone": "+91 90000 00000",
            "total_experience_years": 4,
            "skills": ["Python", "FastAPI", "PostgreSQL"],
        }
    )

    with caplog.at_level("INFO"):
        first = extract_structured_resume_by_id(resume_id, settings=settings, provider=provider)
        second = extract_structured_resume_by_id(resume_id, settings=settings, provider=provider)

    assert provider.call_count == 1
    assert "aarav.mehta@secret.com" not in provider.seen_inputs[0]
    assert "98765 43210" not in provider.seen_inputs[0]
    assert "[EMAIL_ADDRESS]" in provider.seen_inputs[0]

    for result in (first, second):
        assert result.resume_id == resume_id
        assert result.full_name is None
        assert result.email is None
        assert result.phone is None
        assert result.skills == ["Python", "FastAPI", "PostgreSQL"]

    # Ensure logs never contain raw PII, guessed PII, or resume body text.
    for sensitive in (
        "aarav.mehta@secret.com",
        "Aarav Mehta",
        "Guessed Name",
        "guessed@example.com",
        "4 years building backend APIs",
    ):
        assert sensitive not in caplog.text


def test_corrupt_structured_artifact_fails_without_calling_provider(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())
    _seed_anonymized_resume(settings, resume_id)

    bad_path = Path(settings.upload_dir) / "processed_resumes" / f"{resume_id}.json"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("{not-valid-json", encoding="utf-8")

    provider = CountingResumeProvider({"skills": ["Python"]})
    with pytest.raises(AppException) as exc:
        extract_structured_resume_by_id(resume_id, settings=settings, provider=provider)
    assert exc.value.status_code == 422
    assert exc.value.code == "corrupted_processed_resume"
    assert provider.call_count == 0

    # Invalid schema JSON also fails with 422 without calling provider
    bad_path.write_text(json.dumps({"total_experience_years": -5}), encoding="utf-8")
    with pytest.raises(AppException) as schema_exc:
        extract_structured_resume_by_id(resume_id, settings=settings, provider=provider)
    assert schema_exc.value.status_code == 422
    assert schema_exc.value.code == "corrupted_processed_resume"
    assert provider.call_count == 0


def test_invalid_uuid_missing_artifact_invalid_json_and_provider_failures(
    tmp_path: Path, monkeypatch, caplog
) -> None:
    settings = _make_settings(
        tmp_path,
        groq_api_key="groq-secret-xyz",
        openrouter_api_key="openrouter-secret-abc",
    )

    with pytest.raises(AppException) as uuid_exc:
        extract_structured_resume_by_id("invalid-id", settings=settings)
    assert uuid_exc.value.status_code == 400

    missing_id = str(uuid.uuid4())
    with pytest.raises(AppException) as missing_exc:
        extract_structured_resume_by_id(missing_id, settings=settings)
    assert missing_exc.value.status_code == 404
    assert missing_exc.value.code == "artifact_not_found"

    # Invalid JSON from provider -> 422, nothing cached
    resume_id = str(uuid.uuid4())
    _seed_anonymized_resume(settings, resume_id)

    class BadJsonProvider:
        def extract(self, anonymized_text: str) -> str:
            return "not-json-at-all"

    with pytest.raises(AppException) as json_exc:
        extract_structured_resume_by_id(
            resume_id, settings=settings, provider=BadJsonProvider()
        )
    assert json_exc.value.status_code == 422
    assert json_exc.value.code == "invalid_extraction_output"
    assert not (
        Path(settings.upload_dir) / "processed_resumes" / f"{resume_id}.json"
    ).exists()

    # Provider failure (both Groq and OpenRouter fail) -> 502 without leaking secrets/text
    class FailingCompletions:
        def __init__(self, base_url: str) -> None:
            self._base_url = base_url

        def create(self, **kwargs):
            raise APIConnectionError(
                request=httpx.Request("POST", f"{self._base_url}/chat/completions")
            )

    class FailingOpenAI:
        def __init__(self, api_key: str, base_url: str, timeout: float) -> None:
            self.chat = SimpleNamespace(completions=FailingCompletions(base_url))

    monkeypatch.setattr("backend.services.resume_extraction_service.OpenAI", FailingOpenAI)
    with caplog.at_level("WARNING"):
        with pytest.raises(AppException) as fail_exc:
            extract_structured_resume_by_id(
                resume_id,
                settings=settings,
                provider=HostedLLMExtractionProvider(settings=settings),
            )
    assert fail_exc.value.status_code == 502
    assert fail_exc.value.code == "llm_provider_error"
    assert "groq-secret-xyz" not in caplog.text
    assert "openrouter-secret-abc" not in caplog.text
    assert "4 years building backend APIs" not in caplog.text


def test_concurrent_extract_same_resume_calls_provider_once_and_cleans_locks(
    tmp_path: Path,
) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())
    _seed_anonymized_resume(settings, resume_id)

    first_started = threading.Event()
    release_first = threading.Event()
    active_count = 0
    max_concurrent = 0
    call_count = 0
    lock = threading.Lock()
    results: list[Resume] = []
    errors: list[Exception] = []

    class SlowProvider:
        def extract(self, anonymized_text: str) -> str:
            nonlocal active_count, max_concurrent, call_count
            with lock:
                call_count += 1
                active_count += 1
                max_concurrent = max(max_concurrent, active_count)
            first_started.set()
            release_first.wait(timeout=5.0)
            with lock:
                active_count -= 1
            return json.dumps({"skills": ["Python", "FastAPI"]})

    provider = SlowProvider()

    def _run() -> None:
        try:
            res = extract_structured_resume_by_id(
                resume_id, settings=settings, provider=provider
            )
            with lock:
                results.append(res)
        except Exception as exc:
            with lock:
                errors.append(exc)

    t1 = threading.Thread(target=_run)
    t2 = threading.Thread(target=_run)
    t1.start()
    assert first_started.wait(timeout=5.0)
    t2.start()
    release_first.set()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)

    assert not errors
    assert len(results) == 2
    assert call_count == 1
    assert max_concurrent == 1
    assert resume_id not in _RESUME_EXTRACT_LOCKS
    assert all(r.skills == ["Python", "FastAPI"] for r in results)

    # Lock cleanup on exception for a separate uncached resume
    other_id = str(uuid.uuid4())
    _seed_anonymized_resume(settings, other_id)

    class ErrorProvider:
        def extract(self, anonymized_text: str) -> str:
            raise AppException(message="boom", status_code=502, code="llm_provider_error")

    with pytest.raises(AppException):
        extract_structured_resume_by_id(other_id, settings=settings, provider=ErrorProvider())
    assert other_id not in _RESUME_EXTRACT_LOCKS


def test_resume_extract_api_endpoint_privacy_and_caching(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())
    _seed_anonymized_resume(settings, resume_id)

    provider = CountingResumeProvider(
        {
            "full_name": "Should Be Dropped",
            "email": "drop@example.com",
            "phone": "+91 98765 00000",
            "total_experience_years": 4,
            "skills": ["Python", "FastAPI"],
        }
    )

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_resume_extraction_provider] = lambda: provider
    try:
        client = TestClient(app)

        first = client.post(f"/api/v1/resumes/{resume_id}/extract")
        assert first.status_code == 200
        first_data = first.json()
        assert first_data["resume_id"] == resume_id
        assert first_data["full_name"] is None
        assert first_data["email"] is None
        assert first_data["phone"] is None
        assert first_data["skills"] == ["Python", "FastAPI"]
        serialized = json.dumps(first_data)
        assert str(tmp_path) not in serialized
        assert "processed_resumes" not in serialized
        assert "anonymized_text" not in first_data
        assert "4 years building backend APIs" not in serialized

        second = client.post(f"/api/v1/resumes/{resume_id}/extract")
        assert second.status_code == 200
        assert second.json() == first_data
        assert provider.call_count == 1

        assert client.post("/api/v1/resumes/not-a-uuid/extract").status_code == 400
        assert client.post(f"/api/v1/resumes/{uuid.uuid4()}/extract").status_code == 404
    finally:
        app.dependency_overrides.clear()


def test_resume_schema_rejects_extra_fields_and_boolean_experience() -> None:
    # Unexpected top-level field
    with pytest.raises(ValidationError):
        Resume.model_validate({"skills": ["Python"], "unexpected_top": "value"})

    # Unexpected nested model fields
    with pytest.raises(ValidationError):
        Education.model_validate({"degree": "B.Tech", "extra_edu": 1})
    with pytest.raises(ValidationError):
        WorkExperience.model_validate({"job_title": "Engineer", "extra_exp": True})
    with pytest.raises(ValidationError):
        Project.model_validate({"name": "RAGcruiter", "extra_proj": []})
    with pytest.raises(ValidationError):
        Certification.model_validate({"name": "AWS", "extra_cert": "x"})

    # Nested extra field rejected through Resume
    with pytest.raises(ValidationError):
        Resume.model_validate({"education": [{"degree": "M.S.", "unknown": "bad"}]})

    # Boolean experience rejected
    for bad_bool in (True, False):
        with pytest.raises(ValidationError):
            Resume.model_validate({"total_experience_years": bad_bool})

    # Valid int, float, None, and bounds preserved
    assert Resume.model_validate({"total_experience_years": 5}).total_experience_years == 5.0
    assert Resume.model_validate({"total_experience_years": 3.5}).total_experience_years == 3.5
    assert Resume.model_validate({"total_experience_years": None}).total_experience_years is None
    assert Resume.model_validate({"total_experience_years": 0}).total_experience_years == 0.0
    assert Resume.model_validate({"total_experience_years": 80}).total_experience_years == 80.0
    with pytest.raises(ValidationError):
        Resume.model_validate({"total_experience_years": -0.1})
    with pytest.raises(ValidationError):
        Resume.model_validate({"total_experience_years": 80.1})


def test_invalid_utf8_cached_resume_returns_422(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())
    _seed_anonymized_resume(settings, resume_id)

    bad_path = Path(settings.upload_dir) / "processed_resumes" / f"{resume_id}.json"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_bytes(b"\xff\xfe\xfd")

    with pytest.raises(AppException) as get_exc:
        get_structured_resume(resume_id, settings=settings)
    assert get_exc.value.status_code == 422
    assert get_exc.value.code == "corrupted_processed_resume"

    provider = CountingResumeProvider({"skills": ["Python"]})
    with pytest.raises(AppException) as ext_exc:
        extract_structured_resume_by_id(resume_id, settings=settings, provider=provider)
    assert ext_exc.value.status_code == 422
    assert ext_exc.value.code == "corrupted_processed_resume"
    assert provider.call_count == 0


def test_concurrent_non_overwrite_save_exactly_one_wins(
    tmp_path: Path, monkeypatch
) -> None:
    settings = _make_settings(tmp_path)
    resume_id = str(uuid.uuid4())

    real_link = os.link
    barrier = threading.Barrier(2, timeout=5.0)

    def synchronized_link(src, dst) -> None:
        barrier.wait()
        real_link(src, dst)

    monkeypatch.setattr("backend.services.resume_storage_service.os.link", synchronized_link)

    lock = threading.Lock()
    winners: list[list[str]] = []
    conflicts: list[AppException] = []
    unexpected: list[Exception] = []

    def _writer(skills: list[str]) -> None:
        try:
            saved = save_structured_resume(
                resume_id,
                Resume(skills=skills),
                settings=settings,
                overwrite=False,
            )
            with lock:
                winners.append(saved.skills)
        except AppException as exc:
            with lock:
                conflicts.append(exc)
        except Exception as exc:
            with lock:
                unexpected.append(exc)

    t1 = threading.Thread(target=_writer, args=(["Python", "FastAPI"],))
    t2 = threading.Thread(target=_writer, args=(["Go", "gRPC"],))
    t1.start()
    t2.start()
    t1.join(timeout=5.0)
    t2.join(timeout=5.0)
    assert not t1.is_alive()
    assert not t2.is_alive()

    assert not unexpected
    assert len(winners) == 1
    assert len(conflicts) == 1
    assert conflicts[0].status_code == 409
    assert conflicts[0].code == "processed_resume_already_exists"

    # Zero temp files left behind, and final JSON matches winning writer cleanly.
    proc_dir = Path(settings.upload_dir) / "processed_resumes"
    assert list(proc_dir.glob("*.tmp")) == []
    loaded = get_structured_resume(resume_id, settings=settings)
    assert loaded.skills == winners[0]

    # Existing overwrite=True / update behavior still works.
    updated = save_structured_resume(
        resume_id,
        Resume(skills=["Rust", "PostgreSQL"]),
        settings=settings,
        overwrite=True,
    )
    assert updated.skills == ["Rust", "PostgreSQL"]
    assert get_structured_resume(resume_id, settings=settings).skills == ["Rust", "PostgreSQL"]
