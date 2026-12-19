"""Job description upload, validation, text extraction, contact redaction, and indexing."""

from __future__ import annotations

import logging
import uuid
from pathlib import Path

from fastapi import UploadFile

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.models.job_description import (
    JDFileType,
    JobDescriptionUploadResponse,
    StoredJobDescription,
)
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import EmbeddingProvider
from backend.rag.indexing_service import index_job_description, rollback_indexed_document
from backend.rag.vector_store import ChromaVectorStore
from backend.services.jd_storage_service import delete_job_description, save_job_description
from backend.services.pii_anonymization_service import process_resume_pii
from backend.services.resume_ingestion_service import (
    _validate_file_signature,
    _write_upload_with_limit,
    extract_text_from_docx,
    extract_text_from_pdf,
)

logger = logging.getLogger(__name__)

_JD_UPLOAD_SUBDIR = "job_descriptions"
_ALLOWED_JD_EXTENSIONS: dict[str, JDFileType] = {
    ".pdf": "pdf",
    ".docx": "docx",
    ".txt": "txt",
}
_NON_CONTACT_ENTITIES = [
    "PERSON",
    "LOCATION",
    "ORGANIZATION",
    "DATE_TIME",
    "NRP",
    "URL",
    "IP_ADDRESS",
    "CREDIT_CARD",
    "IBAN_CODE",
    "US_SSN",
    "IN_PAN",
    "IN_AADHAAR",
]


def _extract_jd_extension(filename: str | None) -> JDFileType:
    if not filename:
        raise AppException(
            status_code=400,
            code="missing_filename",
            message="Uploaded file must include a filename.",
        )

    suffix = Path(filename).suffix.lower()
    file_type = _ALLOWED_JD_EXTENSIONS.get(suffix)
    if file_type is None:
        raise AppException(
            status_code=400,
            code="unsupported_file_type",
            message="Only PDF, DOCX, and TXT job description files are supported.",
        )
    return file_type


def extract_text_from_txt(file_path: Path) -> str:
    """Validate UTF-8 encoding and absence of NUL bytes, then return text."""
    try:
        raw_bytes = file_path.read_bytes()
    except OSError as exc:
        raise AppException(
            status_code=400,
            code="unreadable_file",
            message="Unable to read the uploaded TXT file.",
        ) from exc

    if b"\x00" in raw_bytes:
        raise AppException(
            status_code=400,
            code="invalid_file_content",
            message="TXT file contains invalid binary NUL bytes.",
        )

    try:
        return raw_bytes.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise AppException(
            status_code=400,
            code="invalid_file_content",
            message="TXT file must be valid UTF-8 encoded text.",
        ) from exc


def _redact_contact_pii(text: str, settings: Settings) -> tuple[str, list[str], int]:
    """Redact only EMAIL_ADDRESS and PHONE_NUMBER while preserving all other JD content."""
    if not settings.jd_redact_contact_pii:
        return text, [], 0

    contact_settings = settings.model_copy(
        update={
            "pii_enabled_entities": ["EMAIL_ADDRESS", "PHONE_NUMBER"],
            "pii_excluded_entities": ["PERSON", "LOCATION", "ORGANIZATION", "DATE_TIME", "NRP"],
            "pii_anonymize_employers_and_institutions": False,
            "pii_anonymize_locations": False,
        }
    )
    result = process_resume_pii(
        text,
        settings=contact_settings,
        excluded_entities=_NON_CONTACT_ENTITIES,
    )
    return result.anonymized_text, result.detected_entity_types, result.detection_count


def _cleanup_failed_jd_ingestion(
    jd_id: str,
    raw_path: Path | None,
    artifact_created: bool,
    index_attempted: bool,
    settings: Settings,
    vector_store: ChromaVectorStore | None,
    bm25_store: BM25Store | None,
) -> None:
    """Independently clean up any partial artifacts without masking the original error."""
    if raw_path is not None and raw_path.exists():
        try:
            raw_path.unlink()
        except OSError as exc:
            logger.warning(
                "Failed to clean up raw JD upload jd_id=%s error_type=%s",
                jd_id,
                type(exc).__name__,
            )

    if artifact_created:
        try:
            delete_job_description(jd_id, settings=settings)
        except Exception as exc:
            logger.warning(
                "Failed to clean up processed JD artifact jd_id=%s error_type=%s",
                jd_id,
                type(exc).__name__,
            )

    if index_attempted:
        try:
            rollback_indexed_document(
                document_id=jd_id,
                document_type="job_description",
                settings=settings,
                vector_store=vector_store,
                bm25_store=bm25_store,
            )
        except Exception as exc:
            logger.warning(
                "Failed to roll back indexed JD jd_id=%s error_type=%s",
                jd_id,
                type(exc).__name__,
            )


async def ingest_job_description(
    upload: UploadFile,
    settings: Settings | None = None,
    *,
    index_document: bool = True,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> JobDescriptionUploadResponse:
    """Validate, store, extract, contact-redact, persist, and index a job description."""
    active_settings = settings or get_settings()
    file_type = _extract_jd_extension(upload.filename)

    jd_id = str(uuid.uuid4())
    upload_dir = Path(active_settings.upload_dir) / _JD_UPLOAD_SUBDIR
    upload_dir.mkdir(parents=True, exist_ok=True)
    destination = upload_dir / f"{jd_id}.{file_type}"

    artifact_created = False
    index_attempted = False

    try:
        size_bytes = await _write_upload_with_limit(
            upload,
            destination,
            active_settings.max_upload_size_bytes,
        )

        if file_type in ("pdf", "docx"):
            _validate_file_signature(destination, file_type)

        if file_type == "pdf":
            extracted_text = extract_text_from_pdf(destination)
        elif file_type == "docx":
            extracted_text = extract_text_from_docx(destination)
        else:
            extracted_text = extract_text_from_txt(destination)

        if not extracted_text.strip():
            raise AppException(
                status_code=422,
                code="empty_document",
                message="Job description document contains no usable text.",
            )

        processed_text, redacted_types, redaction_count = _redact_contact_pii(
            extracted_text,
            active_settings,
        )
        character_count = len(processed_text)

        artifact = StoredJobDescription(
            job_description_id=jd_id,
            file_type=file_type,
            size_bytes=size_bytes,
            character_count=character_count,
            processed_text=processed_text,
            redacted_entity_types=redacted_types,
            redaction_count=redaction_count,
            extracted=None,
        )
        save_job_description(artifact, settings=active_settings)
        artifact_created = True

        if index_document:
            index_attempted = True
            index_job_description(
                jd_id=jd_id,
                jd_text=processed_text,
                settings=active_settings,
                embedding_provider=embedding_provider,
                vector_store=vector_store,
                bm25_store=bm25_store,
            )

        logger.info(
            "Ingested job description jd_id=%s file_type=%s size_bytes=%d char_count=%d redaction_count=%d",
            jd_id,
            file_type,
            size_bytes,
            character_count,
            redaction_count,
        )

        return JobDescriptionUploadResponse(
            success=True,
            message="Job description uploaded and processed successfully.",
            job_description_id=jd_id,
            file_type=file_type,
            size_bytes=size_bytes,
            character_count=character_count,
        )
    except Exception:
        _cleanup_failed_jd_ingestion(
            jd_id=jd_id,
            raw_path=destination,
            artifact_created=artifact_created,
            index_attempted=index_attempted,
            settings=active_settings,
            vector_store=vector_store,
            bm25_store=bm25_store,
        )
        raise
