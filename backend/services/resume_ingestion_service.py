"""Resume ingestion service for validating, storing, and extracting PDF/DOCX resumes."""

import io
from pathlib import Path
import uuid
import zipfile

import docx
from docx.opc.exceptions import PackageNotFoundError
from fastapi import UploadFile, status
from lxml.etree import XMLSyntaxError
import pymupdf

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.pii import PIIAnonymizationResult
from backend.models.resume import ResumeUploadResponse
from backend.services.anonymized_storage_service import (
    delete_anonymized_resume,
    save_anonymized_resume,
)
from backend.services.pii_anonymization_service import process_resume_pii

logger = get_logger(__name__)

_SUPPORTED_EXTENSIONS: dict[str, str] = {
    ".pdf": "pdf",
    ".docx": "docx",
}
_PDF_MAGIC = b"%PDF-"
_ZIP_MAGIC = b"PK\x03\x04"
_CHUNK_SIZE = 64 * 1024  # 64 KB


def _validate_extension(filename: str | None) -> str:
    """Validate and return the normalized file extension (.pdf or .docx)."""
    if not filename or not filename.strip():
        raise AppException(
            message="A filename is required.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="missing_filename",
        )

    extension = Path(filename).suffix.lower()
    if extension not in _SUPPORTED_EXTENSIONS:
        raise AppException(
            message="Unsupported file type. Only PDF and DOCX files are allowed.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="unsupported_file_type",
        )
    return extension


def _validate_file_signature(file_path: Path, extension: str) -> None:
    """Verify actual file signature/structure matches the declared extension."""
    try:
        with file_path.open("rb") as handle:
            header = handle.read(8)
    except OSError as exc:
        raise AppException(
            message="Unable to read uploaded file.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_file_content",
        ) from exc

    if extension == ".pdf":
        if not header.startswith(_PDF_MAGIC):
            raise AppException(
                message="File content does not match a valid PDF signature.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_file_content",
            )
        return

    if extension == ".docx":
        if not header.startswith(_ZIP_MAGIC):
            raise AppException(
                message="File content does not match a valid DOCX signature.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_file_content",
            )
        try:
            with zipfile.ZipFile(file_path, "r") as archive:
                if "word/document.xml" not in archive.namelist():
                    raise AppException(
                        message="File is not a valid DOCX archive.",
                        status_code=status.HTTP_400_BAD_REQUEST,
                        code="invalid_file_content",
                    )
        except (zipfile.BadZipFile, OSError) as exc:
            raise AppException(
                message="Unable to parse the DOCX document. The file may be corrupted or malformed.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                code="corrupted_document",
            ) from exc


def extract_text_from_pdf(file_path: Path) -> str:
    """Extract plain text from a PDF file using PyMuPDF."""
    try:
        pdf_bytes = file_path.read_bytes()
        with pymupdf.open(stream=pdf_bytes, filetype="pdf") as document:
            pages = [page.get_text("text") for page in document]
    except (pymupdf.FileDataError, RuntimeError, ValueError, OSError) as exc:
        raise AppException(
            message="Unable to parse the PDF document. The file may be corrupted or malformed.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="corrupted_document",
        ) from exc

    return "\n".join(part for part in pages if part).strip()


def extract_text_from_docx(file_path: Path) -> str:
    """Extract plain text from a DOCX file using python-docx."""
    try:
        with io.BytesIO(file_path.read_bytes()) as buffer:
            document = docx.Document(buffer)
        segments: list[str] = [
            paragraph.text.strip()
            for paragraph in document.paragraphs
            if paragraph.text and paragraph.text.strip()
        ]
        for table in document.tables:
            for row in table.rows:
                row_text = " ".join(
                    cell.text.strip() for cell in row.cells if cell.text.strip()
                )
                if row_text:
                    segments.append(row_text)
    except (
        PackageNotFoundError,
        zipfile.BadZipFile,
        XMLSyntaxError,
        AttributeError,
        KeyError,
        ValueError,
        TypeError,
        OSError,
    ) as exc:
        raise AppException(
            message="Unable to parse the DOCX document. The file may be corrupted or malformed.",
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="corrupted_document",
        ) from exc

    return "\n".join(segments).strip()


async def _write_upload_with_limit(
    upload: UploadFile,
    destination: Path,
    max_size_bytes: int,
) -> int:
    """Stream an UploadFile to disk while enforcing the maximum byte limit."""
    total_bytes = 0
    with destination.open("wb") as out_file:
        while True:
            chunk = await upload.read(_CHUNK_SIZE)
            if not chunk:
                break
            total_bytes += len(chunk)
            if total_bytes > max_size_bytes:
                raise AppException(
                    message=f"File exceeds the maximum allowed size of {max_size_bytes} bytes.",
                    status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                    code="file_too_large",
                )
            out_file.write(chunk)

    if total_bytes == 0:
        raise AppException(
            message="Uploaded file is empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="empty_file",
        )

    return total_bytes


async def ingest_resume_with_pii(
    file: UploadFile, settings: Settings
) -> tuple[ResumeUploadResponse, PIIAnonymizationResult]:
    """Validate, store with UUID filename, extract text, and anonymize PII internally."""
    extension = _validate_extension(file.filename)
    file_type = _SUPPORTED_EXTENSIONS[extension]

    resume_id = str(uuid.uuid4())
    stored_filename = f"{resume_id}{extension}"
    resumes_dir = Path(settings.upload_dir) / "resumes"
    resumes_dir.mkdir(parents=True, exist_ok=True)
    target_path = resumes_dir / stored_filename

    try:
        size_bytes = await _write_upload_with_limit(
            upload=file,
            destination=target_path,
            max_size_bytes=settings.max_upload_size_bytes,
        )
        _validate_file_signature(target_path, extension)

        if file_type == "pdf":
            extracted_text = extract_text_from_pdf(target_path)
        else:
            extracted_text = extract_text_from_docx(target_path)

        if not extracted_text:
            raise AppException(
                message="No usable text could be extracted from the uploaded document.",
                status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
                code="empty_document",
            )

        pii_result = process_resume_pii(extracted_text, settings=settings)
        save_anonymized_resume(
            resume_id=resume_id,
            pii_result=pii_result,
            settings=settings,
        )
    except Exception:
        try:
            target_path.unlink(missing_ok=True)
        except Exception as cleanup_exc:
            logger.error(
                "Failed to clean up raw upload for resume_id=%s: %s",
                resume_id,
                type(cleanup_exc).__name__,
            )
        try:
            delete_anonymized_resume(resume_id=resume_id, settings=settings)
        except Exception as cleanup_exc:
            logger.error(
                "Failed to clean up anonymized artifact for resume_id=%s: %s",
                resume_id,
                type(cleanup_exc).__name__,
            )
        raise
    finally:
        await file.close()

    logger.info(
        "Ingested resume_id=%s file_type=%s size_bytes=%d character_count=%d pii_status=%s pii_detections=%d",
        resume_id,
        file_type,
        size_bytes,
        len(extracted_text),
        pii_result.status,
        pii_result.detection_count,
    )

    response = ResumeUploadResponse(
        success=True,
        message="Resume uploaded and processed successfully.",
        resume_id=resume_id,
        file_type=file_type,  # type: ignore[arg-type]
        size_bytes=size_bytes,
        character_count=len(extracted_text),
    )
    return response, pii_result


async def ingest_resume(file: UploadFile, settings: Settings) -> ResumeUploadResponse:
    """Validate, store, extract, and anonymize an uploaded resume, returning safe metadata."""
    response, _ = await ingest_resume_with_pii(file=file, settings=settings)
    return response
