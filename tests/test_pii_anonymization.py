"""Tests for PII anonymization, context-aware masking, and RAG privacy boundary."""

from io import BytesIO
from pathlib import Path

from fastapi import UploadFile
import pymupdf
import pytest

from backend.core.config import Settings
from backend.rag.embeddings import FakeEmbeddingProvider
from backend.rag.indexing_service import index_anonymized_resume
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import get_anonymized_resume
from backend.services.pii_anonymization_service import anonymize_pii, process_resume_pii
from backend.services.resume_ingestion_service import ingest_resume_with_pii


def _default_settings(**overrides: object) -> Settings:
    """Create isolated Settings for PII anonymization tests."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_anonymize_synthetic_resume_masks_identifying_details_and_preserves_skills() -> None:
    """Masks person, contact, employer, institution, and location while preserving skills."""
    resume_text = (
        "Rohan Verma\n"
        "Email: rohan.verma@example.com\n"
        "Phone: +91 98765 43210\n"
        "Address: 42 MG Road, Bengaluru\n\n"
        "Skills: Snowflake, LangChain, PostgreSQL, FastAPI, Kubernetes, AWS\n\n"
        "Experience:\n"
        "Senior Backend Engineer worked at Acme FinTech Systems (2021 - 2025)\n"
        "Designed microservices handling 1500000 requests/day.\n\n"
        "Education:\n"
        "B.Tech from Indian Institute of Technology Delhi (2016 - 2020), 9.1 CGPA\n\n"
        "Projects:\n"
        "Built a reporting pipeline for retail banking clients."
    )

    result = process_resume_pii(resume_text, settings=_default_settings())

    assert result.status == "processed"
    assert result.detection_count >= 5

    # Identifying PII removed
    for sensitive in (
        "Rohan Verma",
        "rohan.verma@example.com",
        "98765 43210",
        "Bengaluru",
        "Acme FinTech Systems",
        "Indian Institute of Technology Delhi",
    ):
        assert sensitive not in result.anonymized_text

    # Placeholders present
    assert "[PERSON]" in result.anonymized_text
    assert "[EMAIL_ADDRESS]" in result.anonymized_text
    assert "[PHONE_NUMBER]" in result.anonymized_text
    assert "[ORGANIZATION]" in result.anonymized_text
    assert "[LOCATION]" in result.anonymized_text

    # Skills, job title, project description, and non-PII numbers preserved
    for preserved in (
        "Snowflake",
        "LangChain",
        "PostgreSQL",
        "FastAPI",
        "Kubernetes",
        "AWS",
        "Senior Backend Engineer",
        "2021 - 2025",
        "1500000 requests/day",
        "B.Tech",
        "2016 - 2020",
        "9.1 CGPA",
        "retail banking clients",
    ):
        assert preserved in result.anonymized_text


def test_anonymize_disabled_flags_preserve_locations_and_orgs() -> None:
    """With flags disabled, employers, institutions, and locations are preserved."""
    resume_text = (
        "Rohan Verma\n"
        "Based in Bengaluru\n"
        "Experience:\n"
        "Engineer at Acme FinTech Systems\n"
    )
    settings = _default_settings(
        pii_anonymize_employers_and_institutions=False,
        pii_anonymize_locations=False,
    )
    result = process_resume_pii(resume_text, settings=settings)

    assert "Rohan Verma" not in result.anonymized_text
    assert "Bengaluru" in result.anonymized_text
    assert "Acme FinTech Systems" in result.anonymized_text


def test_anonymize_empty_and_whitespace_inputs() -> None:
    """Empty and whitespace-only inputs return empty_input status."""
    settings = _default_settings()

    empty_res = process_resume_pii("", settings=settings)
    assert empty_res.status == "empty_input"
    assert empty_res.detection_count == 0
    assert empty_res.anonymized_text == ""

    ws_res = process_resume_pii("   \n  ", settings=settings)
    assert ws_res.status == "empty_input"
    assert ws_res.detection_count == 0


def test_anonymize_no_pii_detected() -> None:
    """Text with only technical skills returns no_pii_detected and unchanged text."""
    text = "Skills: Python, FastAPI, PostgreSQL, Docker, Kubernetes"
    result = process_resume_pii(text, settings=_default_settings())

    assert result.status == "no_pii_detected"
    assert result.detection_count == 0
    assert result.detected_entity_types == []
    assert result.anonymized_text == text
    assert anonymize_pii(text, settings=_default_settings()) == text


def test_no_sensitive_values_in_anonymization_logs(
    caplog: pytest.LogCaptureFixture,
) -> None:
    """Anonymization logs never contain raw PII values."""
    text = "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 9876543210"
    with caplog.at_level("INFO"):
        process_resume_pii(text, settings=_default_settings())

    assert "Rohan Verma" not in caplog.text
    assert "rohan.verma@example.com" not in caplog.text
    assert "9876543210" not in caplog.text


@pytest.mark.anyio
async def test_end_to_end_synthetic_resume_artifact_and_chromadb_privacy(
    tmp_path: Path,
) -> None:
    """Employer, institution, location, and contact info are absent from artifact & ChromaDB."""
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text(
        (72, 72),
        (
            "Rohan Verma\n"
            "Email: rohan.verma@example.com\n"
            "Phone: +91 98765-43210\n"
            "Location: Bengaluru\n\n"
            "Skills:\nSnowflake, LangChain, PostgreSQL, FastAPI\n\n"
            "Experience:\n"
            "Backend Engineer worked at Acme FinTech Systems\n\n"
            "Education:\n"
            "B.Tech from Indian Institute of Technology Delhi"
        ),
    )
    pdf_bytes = doc.tobytes()
    doc.close()

    upload = UploadFile(filename="synthetic_cv.pdf", file=BytesIO(pdf_bytes))
    settings = _default_settings(
        upload_dir=str(tmp_path),
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="privacy_test",
        bm25_persist_dir=str(tmp_path / "bm25"),
        embedding_dimensions=32,
    )

    response, _ = await ingest_resume_with_pii(file=upload, settings=settings)
    assert response.success is True

    artifact = get_anonymized_resume(response.resume_id, settings=settings)
    store = ChromaVectorStore(settings=settings)
    embedder = FakeEmbeddingProvider(dimensions=32)

    index_anonymized_resume(
        resume_id=response.resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )

    hits = store.query(
        embedder.embed_query("Snowflake LangChain PostgreSQL FastAPI"),
        top_k=10,
        document_type="resume",
    )
    assert len(hits) >= 1
    combined_chunks = "\n".join(hit.text for hit in hits)

    for forbidden in (
        "Rohan Verma",
        "rohan.verma@example.com",
        "98765-43210",
        "Bengaluru",
        "Acme FinTech Systems",
        "Indian Institute of Technology Delhi",
    ):
        assert forbidden not in artifact.anonymized_text
        assert forbidden not in combined_chunks

    assert "Snowflake" in combined_chunks
    assert "LangChain" in combined_chunks
    assert "PostgreSQL" in combined_chunks
