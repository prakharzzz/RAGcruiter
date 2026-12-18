"""Atomic storage and retrieval for anonymized resume artifacts."""

import os
from pathlib import Path
import tempfile
import uuid

from fastapi import status
from pydantic import ValidationError

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.pii import PIIAnonymizationResult

logger = get_logger(__name__)

_ANONYMIZED_SUBDIR = "anonymized"


def validate_resume_id(resume_id: str) -> str:
    """Validate that resume_id is a canonical UUID string before path construction."""
    if not resume_id or not resume_id.strip():
        raise AppException(
            message="Invalid resume identifier.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_resume_id",
        )
    try:
        parsed = uuid.UUID(resume_id.strip())
    except ValueError as exc:
        raise AppException(
            message="Invalid resume identifier format.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_resume_id",
        ) from exc
    return str(parsed)


def _get_anonymized_dir(settings: Settings) -> Path:
    """Return the configured directory for anonymized resume artifacts."""
    return Path(settings.upload_dir) / _ANONYMIZED_SUBDIR


def _get_artifact_path(resume_id: str, settings: Settings) -> Path:
    """Construct a safe artifact path inside uploads/anonymized/."""
    validated_id = validate_resume_id(resume_id)
    base_dir = _get_anonymized_dir(settings).resolve()
    artifact_path = (base_dir / f"{validated_id}.json").resolve()
    if artifact_path.parent != base_dir:
        raise AppException(
            message="Invalid resume identifier path.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_resume_id",
        )
    return artifact_path


def save_anonymized_resume(
    resume_id: str,
    pii_result: PIIAnonymizationResult,
    settings: Settings | None = None,
) -> Path:
    """Atomically persist anonymized resume text and safe PII metadata as JSON."""
    resolved_settings = settings or get_settings()
    validated_id = validate_resume_id(resume_id)
    anonymized_dir = _get_anonymized_dir(resolved_settings)
    anonymized_dir.mkdir(parents=True, exist_ok=True)
    target_path = _get_artifact_path(validated_id, resolved_settings)

    payload_json = pii_result.model_dump_json(indent=2)
    tmp_path: Path | None = None

    try:
        with tempfile.NamedTemporaryFile(
            mode="w",
            encoding="utf-8",
            dir=anonymized_dir,
            prefix=f".{validated_id}-",
            suffix=".tmp",
            delete=False,
        ) as tmp_file:
            tmp_path = Path(tmp_file.name)
            tmp_file.write(payload_json)
            tmp_file.flush()
            os.fsync(tmp_file.fileno())

        os.replace(tmp_path, target_path)
    except OSError as exc:
        if tmp_path is not None:
            tmp_path.unlink(missing_ok=True)
        logger.error(
            "Failed to write anonymized artifact for resume_id=%s: %s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Failed to store anonymized resume artifact.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="artifact_write_error",
        ) from exc

    logger.info(
        "Stored anonymized artifact: resume_id=%s status=%s detection_count=%d",
        validated_id,
        pii_result.status,
        pii_result.detection_count,
    )
    return target_path


def get_anonymized_resume(
    resume_id: str,
    settings: Settings | None = None,
) -> PIIAnonymizationResult:
    """Load and validate an anonymized resume artifact by UUID."""
    resolved_settings = settings or get_settings()
    validated_id = validate_resume_id(resume_id)
    artifact_path = _get_artifact_path(validated_id, resolved_settings)

    if not artifact_path.is_file():
        raise AppException(
            message="Anonymized resume artifact not found.",
            status_code=status.HTTP_404_NOT_FOUND,
            code="artifact_not_found",
        )

    try:
        raw_json = artifact_path.read_text(encoding="utf-8")
    except OSError as exc:
        logger.error(
            "Failed to read anonymized artifact for resume_id=%s: %s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Unable to read anonymized resume artifact.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="artifact_read_error",
        ) from exc

    try:
        return PIIAnonymizationResult.model_validate_json(raw_json)
    except (ValueError, ValidationError) as exc:
        logger.warning(
            "Malformed anonymized artifact for resume_id=%s: %s",
            validated_id,
            type(exc).__name__,
        )
        raise AppException(
            message="Anonymized resume artifact is corrupted or malformed.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="corrupted_artifact",
        ) from exc


def delete_anonymized_resume(
    resume_id: str,
    settings: Settings | None = None,
) -> None:
    """Remove an anonymized resume artifact if it exists."""
    resolved_settings = settings or get_settings()
    artifact_path = _get_artifact_path(resume_id, resolved_settings)
    artifact_path.unlink(missing_ok=True)
