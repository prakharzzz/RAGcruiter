"""Atomic JSON persistence and retrieval for structured Resume artifacts."""

from __future__ import annotations

import json
import os
from pathlib import Path
import tempfile

from fastapi import status
from pydantic import ValidationError

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.resume import Resume
from backend.services.anonymized_storage_service import validate_resume_id

logger = get_logger(__name__)

_PROCESSED_RESUMES_SUBDIR = "processed_resumes"


def _get_processed_resumes_dir(settings: Settings) -> Path:
    """Return the configured directory for structured resume artifacts."""
    return Path(settings.upload_dir) / _PROCESSED_RESUMES_SUBDIR


def _get_artifact_path(resume_id: str, settings: Settings) -> Path:
    """Construct a path-traversal-safe artifact path inside uploads/processed_resumes/."""
    validated_id = validate_resume_id(resume_id)
    base_dir = _get_processed_resumes_dir(settings).resolve()
    artifact_path = (base_dir / f"{validated_id}.json").resolve()
    if artifact_path.parent != base_dir:
        raise AppException(
            message="Invalid resume identifier path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_resume_id",
        )
    return artifact_path


def _sanitize_resume_privacy(resume: Resume, validated_id: str) -> Resume:
    """Enforce privacy invariants: preserve resume_id and force masked PII fields to None."""
    return resume.model_copy(
        update={
            "resume_id": validated_id,
            "full_name": None,
            "email": None,
            "phone": None,
        }
    )


def _cleanup_temp_file(tmp_path: Path | None, validated_id: str) -> None:
    """Best-effort temp-file removal that never masks the original storage error."""
    if tmp_path is None:
        return
    try:
        tmp_path.unlink(missing_ok=True)
    except OSError as cleanup_exc:
        logger.warning(
            "Failed to remove temporary structured resume file resume_id=%s error_type=%s",
            validated_id,
            type(cleanup_exc).__name__,
        )


def _write_json_atomic(
    target_path: Path,
    payload: str,
    validated_id: str,
    *,
    overwrite: bool,
) -> None:
    """Write JSON atomically via a flushed/fsync'd temp file.

    - ``overwrite=True`` uses ``os.replace`` for atomic replacement.
    - ``overwrite=False`` uses ``os.link`` for atomic create-if-not-exists visibility
      so concurrent writers cannot overwrite each other and readers never observe
      a partially written file.
    """
    target_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path: Path | None = None
    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=target_path.parent,
            prefix=f".{validated_id}-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        if overwrite:
            os.replace(tmp_path, target_path)
            tmp_path = None
        else:
            try:
                os.link(tmp_path, target_path)
            except FileExistsError as exc:
                raise AppException(
                    message="Structured resume artifact already exists.",
                    status_code=status.HTTP_409_CONFLICT,
                    code="processed_resume_already_exists",
                ) from exc
    except AppException:
        raise
    except OSError as exc:
        logger.error(
            "Failed to write structured resume artifact resume_id=%s error_type=%s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Failed to store structured resume artifact.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="resume_storage_error",
        ) from exc
    finally:
        _cleanup_temp_file(tmp_path, validated_id)


def save_structured_resume(
    resume_id: str,
    resume: Resume,
    settings: Settings | None = None,
    *,
    overwrite: bool = False,
) -> Resume:
    """Atomically persist a validated structured Resume artifact."""
    resolved_settings = settings or get_settings()
    validated_id = validate_resume_id(resume_id)
    target_path = _get_artifact_path(validated_id, resolved_settings)

    if target_path.exists() and not overwrite:
        raise AppException(
            message="Structured resume artifact already exists.",
            status_code=status.HTTP_409_CONFLICT,
            code="processed_resume_already_exists",
        )

    sanitized = _sanitize_resume_privacy(resume, validated_id)
    _write_json_atomic(
        target_path,
        sanitized.model_dump_json(indent=2),
        validated_id,
        overwrite=overwrite,
    )

    logger.info(
        "Stored structured resume artifact: resume_id=%s skills=%d experience=%d education=%d",
        validated_id,
        len(sanitized.skills),
        len(sanitized.work_experience),
        len(sanitized.education),
    )
    return sanitized


def get_structured_resume(
    resume_id: str,
    settings: Settings | None = None,
) -> Resume:
    """Load and validate a cached structured Resume artifact by UUID."""
    resolved_settings = settings or get_settings()
    validated_id = validate_resume_id(resume_id)
    target_path = _get_artifact_path(validated_id, resolved_settings)

    if not target_path.is_file():
        raise AppException(
            message="Structured resume artifact not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="processed_resume_not_found",
        )

    try:
        raw_json = target_path.read_text(encoding="utf-8")
    except UnicodeDecodeError as exc:
        logger.warning(
            "Invalid UTF-8 in structured resume artifact resume_id=%s error_type=%s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Structured resume artifact is corrupted or malformed.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="corrupted_processed_resume",
        ) from exc
    except OSError as exc:
        logger.error(
            "Failed to read structured resume artifact resume_id=%s error_type=%s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Unable to read structured resume artifact.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="artifact_read_error",
        ) from exc

    try:
        payload = json.loads(raw_json)
        validated = Resume.model_validate(payload)
    except (ValueError, json.JSONDecodeError, ValidationError) as exc:
        logger.warning(
            "Malformed structured resume artifact resume_id=%s error_type=%s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Structured resume artifact is corrupted or malformed.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="corrupted_processed_resume",
        ) from exc

    return _sanitize_resume_privacy(validated, validated_id)


def update_structured_resume(
    resume_id: str,
    resume: Resume,
    settings: Settings | None = None,
) -> Resume:
    """Update an existing structured Resume artifact atomically."""
    resolved_settings = settings or get_settings()
    validated_id = validate_resume_id(resume_id)
    target_path = _get_artifact_path(validated_id, resolved_settings)

    if not target_path.is_file():
        raise AppException(
            message="Structured resume artifact not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="processed_resume_not_found",
        )

    return save_structured_resume(
        validated_id,
        resume,
        settings=resolved_settings,
        overwrite=True,
    )


def delete_structured_resume(
    resume_id: str,
    settings: Settings | None = None,
) -> bool:
    """Delete a structured Resume artifact if it exists. Returns True if removed."""
    resolved_settings = settings or get_settings()
    validated_id = validate_resume_id(resume_id)
    target_path = _get_artifact_path(validated_id, resolved_settings)

    if not target_path.exists():
        return False

    try:
        target_path.unlink()
        return True
    except OSError as exc:
        logger.error(
            "Failed to delete structured resume artifact resume_id=%s error_type=%s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Failed to delete structured resume artifact.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="artifact_delete_error",
        ) from exc
