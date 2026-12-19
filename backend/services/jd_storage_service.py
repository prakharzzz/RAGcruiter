"""Atomic JSON artifact storage for processed job descriptions."""

from __future__ import annotations

import json
import logging
import os
import tempfile
import uuid
from pathlib import Path

from pydantic import ValidationError

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.models.job_description import StoredJobDescription

logger = logging.getLogger(__name__)

_PROCESSED_JDS_SUBDIR = "processed_jds"


def validate_jd_id(jd_id: str) -> str:
    """Validate and normalize a job description UUID string."""
    try:
        parsed = uuid.UUID(jd_id)
    except (ValueError, TypeError, AttributeError) as exc:
        raise AppException(
            status_code=400,
            code="invalid_job_description_id",
            message="Invalid job description identifier format.",
        ) from exc
    return str(parsed)


def _get_processed_jds_dir(settings: Settings) -> Path:
    return Path(settings.upload_dir) / _PROCESSED_JDS_SUBDIR


def _get_jd_artifact_path(jd_id: str, settings: Settings) -> Path:
    normalized_id = validate_jd_id(jd_id)
    return _get_processed_jds_dir(settings) / f"{normalized_id}.json"


def _write_json_atomic(target_path: Path, payload: str) -> None:
    """Write JSON payload atomically using a temp file in the same directory."""
    target_path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp_name = tempfile.mkstemp(
        dir=str(target_path.parent),
        prefix=f".{target_path.stem}.",
        suffix=".tmp",
    )
    tmp_path = Path(tmp_name)
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(payload)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(tmp_path, target_path)
    except Exception:
        if tmp_path.exists():
            try:
                tmp_path.unlink()
            except OSError:
                logger.warning("Failed to clean up temporary JD artifact file.")
        raise


def save_job_description(
    artifact: StoredJobDescription,
    settings: Settings | None = None,
    *,
    overwrite: bool = False,
) -> StoredJobDescription:
    """Persist a validated StoredJobDescription artifact atomically."""
    active_settings = settings or get_settings()
    normalized_id = validate_jd_id(artifact.job_description_id)
    normalized_artifact = artifact.model_copy(update={"job_description_id": normalized_id})
    target_path = _get_jd_artifact_path(normalized_id, active_settings)

    if target_path.exists() and not overwrite:
        raise AppException(
            status_code=409,
            code="job_description_already_exists",
            message="Job description artifact already exists.",
        )

    try:
        _write_json_atomic(target_path, normalized_artifact.model_dump_json(indent=2))
    except AppException:
        raise
    except OSError as exc:
        logger.error(
            "Failed to persist job description artifact jd_id=%s error_type=%s",
            normalized_id,
            type(exc).__name__,
        )
        raise AppException(
            status_code=500,
            code="jd_storage_error",
            message="Failed to store job description artifact.",
        ) from exc

    return normalized_artifact


def get_job_description(
    jd_id: str,
    settings: Settings | None = None,
) -> StoredJobDescription:
    """Load and validate a stored job description artifact by UUID."""
    active_settings = settings or get_settings()
    normalized_id = validate_jd_id(jd_id)
    target_path = _get_jd_artifact_path(normalized_id, active_settings)

    if not target_path.is_file():
        raise AppException(
            status_code=404,
            code="job_description_not_found",
            message="Job description not found.",
        )

    try:
        raw_content = target_path.read_text(encoding="utf-8")
        payload = json.loads(raw_content)
        return StoredJobDescription.model_validate(payload)
    except (OSError, json.JSONDecodeError, ValidationError) as exc:
        logger.error(
            "Failed to load job description artifact jd_id=%s error_type=%s",
            normalized_id,
            type(exc).__name__,
        )
        raise AppException(
            status_code=500,
            code="corrupt_jd_artifact",
            message="Stored job description artifact is unreadable or malformed.",
        ) from exc


def update_job_description(
    artifact: StoredJobDescription,
    settings: Settings | None = None,
) -> StoredJobDescription:
    """Update an existing stored job description artifact atomically."""
    active_settings = settings or get_settings()
    normalized_id = validate_jd_id(artifact.job_description_id)
    target_path = _get_jd_artifact_path(normalized_id, active_settings)

    if not target_path.is_file():
        raise AppException(
            status_code=404,
            code="job_description_not_found",
            message="Job description not found.",
        )

    return save_job_description(artifact, settings=active_settings, overwrite=True)


def delete_job_description(
    jd_id: str,
    settings: Settings | None = None,
) -> bool:
    """Delete a stored job description artifact if it exists. Returns True if deleted."""
    active_settings = settings or get_settings()
    normalized_id = validate_jd_id(jd_id)
    target_path = _get_jd_artifact_path(normalized_id, active_settings)

    if not target_path.exists():
        return False

    try:
        target_path.unlink()
        return True
    except OSError as exc:
        logger.error(
            "Failed to delete job description artifact jd_id=%s error_type=%s",
            normalized_id,
            type(exc).__name__,
        )
        raise AppException(
            status_code=500,
            code="jd_storage_error",
            message="Failed to delete job description artifact.",
        ) from exc
