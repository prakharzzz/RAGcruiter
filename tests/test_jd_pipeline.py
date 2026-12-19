"""End-to-end API and hybrid retrieval isolation tests for job descriptions."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.v1.endpoints.job_descriptions import (
    get_jd_embedding_provider,
    get_jd_extraction_provider,
)
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.main import app
from backend.models.pii import PIIAnonymizationResult
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import FakeEmbeddingProvider
from backend.rag.indexing_service import index_anonymized_resume
from backend.rag.retrieval_service import (
    hybrid_search_job_descriptions,
    hybrid_search_resumes,
)
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import save_anonymized_resume


class FakeJDExtractionProvider:
    def extract(self, jd_text: str) -> str:
        return json.dumps(
            {
                "job_title": "Senior Python Engineer",
                "company_name": "Acme Robotics",
                "summary": "Build backend APIs and retrieval pipelines.",
                "required_skills": ["Python", "FastAPI", "PostgreSQL"],
                "preferred_skills": ["Kubernetes"],
                "required_experience": 4,
                "preferred_experience": 6,
                "education_requirements": ["Bachelor's in Computer Science"],
                "responsibilities": ["Design scalable backend services"],
                "required_qualifications": ["4+ years Python"],
                "preferred_qualifications": ["Distributed systems"],
                "technical_skills": ["Python", "FastAPI", "PostgreSQL", "Kubernetes"],
                "soft_skills": ["Communication"],
            }
        )


def _make_settings(tmp_path: Path) -> Settings:
    return Settings(
        upload_dir=str(tmp_path / "uploads"),
        chroma_persist_dir=str(tmp_path / "chroma"),
        bm25_persist_dir=str(tmp_path / "bm25"),
        max_upload_size_bytes=1024 * 1024,
        embedding_dimensions=16,
    )


def test_jd_api_upload_extract_get_and_validation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    fake_embedder = FakeEmbeddingProvider(dimensions=16)
    fake_extractor = FakeJDExtractionProvider()

    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_jd_embedding_provider] = lambda: fake_embedder
    app.dependency_overrides[get_jd_extraction_provider] = lambda: fake_extractor

    try:
        client = TestClient(app)
        jd_content = (
            "Senior Python Engineer\n"
            "Company: Acme Robotics\n"
            "Location: Bengaluru\n"
            "Contact: hiring@acmerobotics.com or +91 98765 43210\n"
            "Must have 4 years Python, FastAPI, PostgreSQL.\n"
        ).encode("utf-8")

        upload_resp = client.post(
            "/api/v1/job-descriptions/upload",
            files={"file": ("backend_jd.txt", jd_content, "text/plain")},
        )
        assert upload_resp.status_code == 201
        upload_data = upload_resp.json()
        jd_id = upload_data["job_description_id"]
        assert upload_data["success"] is True
        assert upload_data["file_type"] == "txt"
        assert "processed_text" not in upload_data
        assert "hiring@acmerobotics.com" not in json.dumps(upload_data)
        assert str(tmp_path) not in json.dumps(upload_data)

        get_before = client.get(f"/api/v1/job-descriptions/{jd_id}")
        assert get_before.status_code == 200
        before_data = get_before.json()
        assert before_data["extracted"] is None
        assert "processed_text" not in before_data
        assert str(tmp_path) not in json.dumps(before_data)

        extract_resp = client.post(f"/api/v1/job-descriptions/{jd_id}/extract")
        assert extract_resp.status_code == 200
        extract_data = extract_resp.json()
        assert extract_data["job_description_id"] == jd_id
        assert extract_data["job_title"] == "Senior Python Engineer"
        assert extract_data["required_experience"] == 4.0

        get_after = client.get(f"/api/v1/job-descriptions/{jd_id}")
        assert get_after.status_code == 200
        assert get_after.json()["extracted"]["job_title"] == "Senior Python Engineer"

        # Error cases
        assert client.get("/api/v1/job-descriptions/not-a-uuid").status_code == 400
        assert client.get(f"/api/v1/job-descriptions/{uuid.uuid4()}").status_code == 404
        bad_upload = client.post(
            "/api/v1/job-descriptions/upload",
            files={"file": ("bad.exe", b"binary", "application/octet-stream")},
        )
        assert bad_upload.status_code == 400
    finally:
        app.dependency_overrides.clear()


def test_hybrid_jd_retrieval_isolated_from_resumes(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=16)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)

    # 1. Index a resume with matching keywords
    resume_id = str(uuid.uuid4())
    save_anonymized_resume(
        resume_id=resume_id,
        pii_result=PIIAnonymizationResult(
            anonymized_text="Experience\nBuilt FastAPI microservices with PostgreSQL and Python.",
            detected_entity_types=[],
            detection_count=0,
            original_character_count=62,
            anonymized_character_count=62,
            status="no_pii_detected",
        ),
        settings=settings,
    )
    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )

    # 2. Upload & index a JD via API with matching keywords
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_jd_embedding_provider] = lambda: embedder
    try:
        client = TestClient(app)
        jd_resp = client.post(
            "/api/v1/job-descriptions/upload",
            files={
                "file": (
                    "jd.txt",
                    b"Requirements\nSeeking FastAPI and PostgreSQL engineer for Python APIs.",
                    "text/plain",
                )
            },
        )
        assert jd_resp.status_code == 201
        jd_id = jd_resp.json()["job_description_id"]
    finally:
        app.dependency_overrides.clear()

    # 3. Verify JD hybrid search returns only job_description chunks
    jd_hits = hybrid_search_job_descriptions(
        query_text="FastAPI PostgreSQL Python",
        top_k=5,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert len(jd_hits) >= 1
    assert all(hit.document_type == "job_description" for hit in jd_hits)
    assert all(hit.document_id == jd_id for hit in jd_hits)

    # 4. Verify resume hybrid search returns only resume candidates
    resume_hits = hybrid_search_resumes(
        query_text="FastAPI PostgreSQL Python",
        top_k=5,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert len(resume_hits) == 1
    assert resume_hits[0].resume_id == resume_id

    # 5. Validation checks on hybrid_search_job_descriptions
    with pytest.raises(AppException) as empty_exc:
        hybrid_search_job_descriptions(query_text="   ", top_k=5, settings=settings)
    assert empty_exc.value.status_code == 400

    with pytest.raises(AppException) as topk_exc:
        hybrid_search_job_descriptions(query_text="Python", top_k=0, settings=settings)
    assert topk_exc.value.status_code == 400
