"""Tests for resume document ingestion endpoint and service."""

import io
from pathlib import Path
import uuid
import zipfile

import docx
from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.core.config import Settings
from backend.main import create_app
from backend.services.resume_ingestion_service import (
    extract_text_from_docx,
    extract_text_from_pdf,
)


def _make_pdf_bytes(text: str | None) -> bytes:
    """Create an in-memory PDF document using PyMuPDF."""
    doc = pymupdf.open()
    page = doc.new_page()
    if text:
        page.insert_text((72, 72), text)
    pdf_bytes = doc.tobytes()
    doc.close()
    return pdf_bytes


def _make_docx_bytes(paragraphs: list[str], table_row: list[str] | None = None) -> bytes:
    """Create an in-memory DOCX document using python-docx."""
    doc = docx.Document()
    for para in paragraphs:
        doc.add_paragraph(para)
    if table_row:
        table = doc.add_table(rows=1, cols=len(table_row))
        for idx, cell_text in enumerate(table_row):
            table.cell(0, idx).text = cell_text
    buffer = io.BytesIO()
    doc.save(buffer)
    return buffer.getvalue()


def _make_test_client(tmp_path: Path, max_upload_size_bytes: int = 5 * 1024 * 1024) -> TestClient:
    """Build a TestClient backed by a temporary upload directory."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        upload_dir=str(tmp_path),
        max_upload_size_bytes=max_upload_size_bytes,
    )
    return TestClient(create_app(app_settings=settings))


def test_valid_pdf_upload_and_extraction(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Valid PDF returns 201 with safe metadata, extracts internally, and hides PII."""
    client = _make_test_client(tmp_path)
    synthetic_text = (
        "Jane Candidate\njane.candidate@example.com\n+1-555-0199\n"
        "Senior Python Engineer\nFastAPI"
    )
    pdf_bytes = _make_pdf_bytes(synthetic_text)

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("../../candidate_resume.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["message"] == "Resume uploaded and processed successfully."
    assert body["file_type"] == "pdf"
    assert body["size_bytes"] == len(pdf_bytes)
    assert body["character_count"] > 0

    # Sensitive text and internal storage filename must not be exposed
    assert "extracted_text" not in body
    assert "stored_filename" not in body
    for pii in ("Jane Candidate", "jane.candidate@example.com", "+1-555-0199", "Senior Python Engineer"):
        assert pii not in response.text
        assert pii not in caplog.text

    # Storage uses a UUID-based filename, never the original filename
    uuid.UUID(body["resume_id"])
    stored_path = tmp_path / "resumes" / f"{body['resume_id']}.pdf"
    assert stored_path.is_file()
    assert not (tmp_path / "resumes" / "candidate_resume.pdf").exists()

    # Internal PDF extraction still works and matches reported character_count
    extracted = extract_text_from_pdf(stored_path)
    assert "Senior Python Engineer" in extracted
    assert body["character_count"] == len(extracted)


def test_valid_docx_upload_and_extraction(tmp_path: Path, caplog: pytest.LogCaptureFixture) -> None:
    """Valid DOCX returns 201 with safe metadata, extracts internally, and hides PII."""
    client = _make_test_client(tmp_path)
    docx_bytes = _make_docx_bytes(
        paragraphs=["Alex Applicant", "alex.applicant@example.com", "555-0142", "Backend Developer"],
        table_row=["Python", "FastAPI", "PostgreSQL"],
    )

    response = client.post(
        "/api/v1/resumes/upload",
        files={
            "file": (
                "resume.docx",
                docx_bytes,
                "application/vnd.openxmlformats-officedocument.wordprocessingml.document",
            )
        },
    )

    assert response.status_code == 201
    body = response.json()
    assert body["success"] is True
    assert body["message"] == "Resume uploaded and processed successfully."
    assert body["file_type"] == "docx"
    assert body["size_bytes"] == len(docx_bytes)
    assert body["character_count"] > 0

    assert "extracted_text" not in body
    assert "stored_filename" not in body
    for pii in ("Alex Applicant", "alex.applicant@example.com", "555-0142", "Backend Developer"):
        assert pii not in response.text
        assert pii not in caplog.text

    stored_path = tmp_path / "resumes" / f"{body['resume_id']}.docx"
    assert stored_path.is_file()

    # Internal DOCX extraction still works and matches reported character_count
    extracted = extract_text_from_docx(stored_path)
    assert "Backend Developer" in extracted
    assert "FastAPI" in extracted
    assert body["character_count"] == len(extracted)


def test_unsupported_extension_rejected(tmp_path: Path) -> None:
    """Uploading an unsupported extension returns 400 and leaves no stored files."""
    client = _make_test_client(tmp_path)
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("resume.txt", b"Plain text resume", "text/plain")},
    )

    assert response.status_code == 400
    body = response.json()
    assert body["success"] is False
    assert body["error"]["code"] == "unsupported_file_type"
    resumes_dir = tmp_path / "resumes"
    assert not resumes_dir.exists() or list(resumes_dir.iterdir()) == []


def test_invalid_pdf_signature_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """Non-PDF bytes with .pdf extension fail signature check and leave no partial file."""
    client = _make_test_client(tmp_path)
    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("fake.pdf", b"This is not actually a PDF", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_file_content"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_invalid_docx_archive_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """A plain ZIP renamed to .docx fails DOCX structure check and is cleaned up."""
    client = _make_test_client(tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("hello.txt", "not a docx")

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("fake.docx", buf.getvalue(), "application/octet-stream")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "invalid_file_content"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_oversized_upload_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """Uploads exceeding max_upload_size_bytes return 413 and leave no partial file."""
    client = _make_test_client(tmp_path, max_upload_size_bytes=128)
    pdf_bytes = _make_pdf_bytes("A" * 500)

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("big.pdf", pdf_bytes, "application/pdf")},
    )

    assert response.status_code == 413
    assert response.json()["error"]["code"] == "file_too_large"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_corrupted_pdf_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """Corrupted PDF with valid %PDF- header returns 422 and leaves no partial file."""
    client = _make_test_client(tmp_path)
    corrupted_pdf = b"%PDF-1.4\n%corrupted-binary-garbage-without-xref"

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("corrupted.pdf", corrupted_pdf, "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "corrupted_document"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_corrupted_docx_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """Corrupted DOCX with malformed XML returns 422 and leaves no partial file."""
    client = _make_test_client(tmp_path)
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w") as zf:
        zf.writestr("[Content_Types].xml", "<Types></Types>")
        zf.writestr("word/document.xml", "<w:document><unclosed>")

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("corrupted.docx", buf.getvalue(), "application/octet-stream")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "corrupted_document"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_empty_pdf_document_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """PDF with no extractable text returns 422 and is not retained on disk."""
    client = _make_test_client(tmp_path)
    blank_pdf = _make_pdf_bytes(None)

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("blank.pdf", blank_pdf, "application/pdf")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_empty_docx_document_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """DOCX with no extractable text returns 422 and is not retained on disk."""
    client = _make_test_client(tmp_path)
    blank_docx = _make_docx_bytes(paragraphs=["   ", ""])

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("blank.docx", blank_docx, "application/octet-stream")},
    )

    assert response.status_code == 422
    assert response.json()["error"]["code"] == "empty_document"
    assert list((tmp_path / "resumes").iterdir()) == []


def test_zero_byte_file_rejected_and_cleaned_up(tmp_path: Path) -> None:
    """Zero-byte file returns 400 and leaves no partial file."""
    client = _make_test_client(tmp_path)

    response = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("empty.pdf", b"", "application/pdf")},
    )

    assert response.status_code == 400
    assert response.json()["error"]["code"] == "empty_file"
    assert list((tmp_path / "resumes").iterdir()) == []
