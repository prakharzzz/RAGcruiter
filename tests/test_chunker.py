"""Tests for section-aware resume and job description chunking."""

import uuid

import pytest

from backend.core.exceptions import AppException
from backend.rag.chunker import build_chunk_id, chunk_text


def test_resume_section_aware_chunking_and_metadata() -> None:
    """Resume sections are detected and chunks carry safe deterministic metadata."""
    resume_id = str(uuid.uuid4())
    anonymized_resume = (
        "[PERSON]\n"
        "Email: [EMAIL_ADDRESS]\n\n"
        "Summary:\n"
        "Backend engineer focused on Python APIs.\n\n"
        "Skills:\n"
        "Python, FastAPI, PostgreSQL, Docker\n\n"
        "Experience:\n"
        "Senior Backend Developer building distributed services.\n\n"
        "Projects:\n"
        "RAGcruiter document parser.\n\n"
        "Education:\n"
        "B.Tech in Computer Science"
    )

    chunks = chunk_text(
        text=anonymized_resume,
        document_id=resume_id,
        document_type="resume",
    )

    sections = [c.metadata.section for c in chunks]
    assert "summary" in sections
    assert "skills" in sections
    assert "experience" in sections
    assert "projects" in sections
    assert "education" in sections

    for idx, chunk in enumerate(chunks):
        assert chunk.chunk_id == build_chunk_id("resume", resume_id, idx)
        assert chunk.metadata.document_id == resume_id
        assert chunk.metadata.document_type == "resume"
        assert chunk.metadata.chunk_index == idx
        assert set(chunk.metadata.model_dump().keys()) == {
            "document_id",
            "document_type",
            "section",
            "chunk_index",
        }


def test_job_description_section_chunking() -> None:
    """Job description headings map to normalized JD section names."""
    jd_id = str(uuid.uuid4())
    jd_text = (
        "Overview:\nBuild AI recruiting pipelines.\n\n"
        "Responsibilities:\nDesign FastAPI microservices.\n\n"
        "Requirements:\n3+ years Python and PostgreSQL.\n\n"
        "Preferred:\nExperience with ChromaDB."
    )

    chunks = chunk_text(
        text=jd_text,
        document_id=jd_id,
        document_type="job_description",
    )

    sections = {c.metadata.section for c in chunks}
    assert {"overview", "responsibilities", "requirements", "preferred"} <= sections


def test_chunk_size_and_overlap_boundaries() -> None:
    """Long sections split into multiple chunks respecting chunk_size_chars."""
    doc_id = str(uuid.uuid4())
    paragraphs = [f"Paragraph {i}: " + ("Python FastAPI " * 20) for i in range(6)]
    text = "Experience:\n" + "\n\n".join(paragraphs)

    chunks = chunk_text(
        text=text,
        document_id=doc_id,
        document_type="resume",
        chunk_size_chars=400,
        chunk_overlap_chars=60,
    )

    assert len(chunks) > 2
    for chunk in chunks:
        assert len(chunk.text) <= 400


def test_empty_chunk_input_raises_400() -> None:
    """Empty or whitespace text raises 400 empty_input."""
    with pytest.raises(AppException) as exc_info:
        chunk_text("   \n  ", document_id=str(uuid.uuid4()), document_type="resume")

    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "empty_input"
