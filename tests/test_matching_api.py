"""Tests for Module 10 Phase 3: Matching API, orchestration, multi-ID filtering, and privacy."""

from __future__ import annotations

import json
import uuid
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from backend.api.v1.endpoints.matching import (
    get_matching_bm25_store,
    get_matching_embedding_provider,
    get_matching_resume_extraction_provider,
    get_matching_vector_store,
)
from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.main import app
from backend.models.job_description import JobDescription, StoredJobDescription
from backend.models.pii import PIIAnonymizationResult
from backend.models.rag import ChunkMetadata, TextChunk
from backend.models.resume import Education, Resume, WorkExperience
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import FakeEmbeddingProvider
from backend.rag.retrieval_service import hybrid_search_resumes
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import save_anonymized_resume
from backend.services.jd_storage_service import save_job_description
from backend.services.resume_storage_service import save_structured_resume


class CapturingEmbeddingProvider:
    """Deterministic fake embedder recording every outbound query string."""

    def __init__(self, dimensions: int = 32) -> None:
        self._delegate = FakeEmbeddingProvider(dimensions=dimensions)
        self.queries: list[str] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return self._delegate.embed_documents(texts)

    def embed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        return self._delegate.embed_query(text)


class FakeResumeExtractor:
    """Fake extractor capturing inputs and optionally raising per call."""

    def __init__(
        self,
        payloads: dict[str, dict] | None = None,
        error: Exception | None = None,
        default_payload: dict | None = None,
    ) -> None:
        self.payloads = payloads or {}
        self.error = error
        self.default_payload = default_payload
        self.calls: list[str] = []

    def extract(self, anonymized_text: str) -> str:
        self.calls.append(anonymized_text)
        if self.error is not None:
            raise self.error
        for marker, payload in self.payloads.items():
            if marker in anonymized_text:
                return json.dumps(payload)
        if self.default_payload is not None:
            return json.dumps(self.default_payload)
        raise AssertionError("Unexpected extraction call with no matching payload.")


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "upload_dir": str(tmp_path / "uploads"),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "chroma_collection_name": f"match_test_{uuid.uuid4().hex[:8]}",
        "bm25_persist_dir": str(tmp_path / "bm25"),
        "bm25_db_filename": "match_bm25.sqlite3",
        "embedding_dimensions": 32,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _seed_jd(
    settings: Settings,
    jd_id: str | None = None,
    extracted: JobDescription | None = None,
    processed_text: str = (
        "UNIQUE_BOILERPLATE_FOOTER Equal opportunity employer offering free snacks.\n"
        "Company: SecretAcmeCorp\n"
        "Summary: UNIQUE_SUMMARY_PITCH\n"
        "Required: Python, FastAPI, PostgreSQL.\n"
    ),
) -> str:
    resolved_id = jd_id or str(uuid.uuid4())
    save_job_description(
        StoredJobDescription(
            job_description_id=resolved_id,
            file_type="txt",
            size_bytes=len(processed_text.encode("utf-8")),
            character_count=len(processed_text),
            processed_text=processed_text,
            extracted=extracted,
        ),
        settings=settings,
        overwrite=True,
    )
    return resolved_id


def _default_extracted_jd(jd_id: str) -> JobDescription:
    return JobDescription(
        job_description_id=jd_id,
        job_title="Senior Python Backend Engineer",
        company_name="SecretAcmeCorp",
        summary="UNIQUE_SUMMARY_PITCH leading awesome teams.",
        required_skills=["Python", "FastAPI", "PostgreSQL"],
        preferred_skills=["Kubernetes"],
        required_experience=4.0,
        preferred_experience=6.0,
        education_requirements=["Bachelor's in Computer Science"],
        responsibilities=["Design scalable REST APIs"],
        required_qualifications=["Strong Python background"],
        preferred_qualifications=["Cloud deployments"],
        technical_skills=["Python", "FastAPI", "PostgreSQL", "Docker"],
        soft_skills=["Collaboration"],
    )


def _seed_resume_chunks(
    vector_store: ChromaVectorStore,
    bm25_store: BM25Store,
    embedder: CapturingEmbeddingProvider,
    resume_id: str,
    sections: list[tuple[str, str]],
) -> None:
    chunks = [
        TextChunk(
            chunk_id=f"resume:{resume_id}:{idx}",
            text=text,
            metadata=ChunkMetadata(
                document_id=resume_id,
                document_type="resume",
                section=section,
                chunk_index=idx,
            ),
        )
        for idx, (section, text) in enumerate(sections)
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    vector_store.upsert_chunks(chunks, vectors)
    bm25_store.upsert_chunks(chunks)


def _seed_anonymized(
    settings: Settings,
    resume_id: str,
    anonymized_text: str,
) -> None:
    save_anonymized_resume(
        resume_id=resume_id,
        pii_result=PIIAnonymizationResult(
            anonymized_text=anonymized_text,
            detected_entity_types=["PERSON", "EMAIL_ADDRESS", "PHONE_NUMBER"],
            detection_count=3,
            original_character_count=len(anonymized_text) + 25,
            anonymized_character_count=len(anonymized_text),
            status="processed",
        ),
        settings=settings,
    )


def _override_deps(
    settings: Settings,
    embedder: CapturingEmbeddingProvider,
    vector_store: ChromaVectorStore,
    bm25_store: BM25Store,
    extractor: FakeResumeExtractor,
) -> None:
    app.dependency_overrides[get_settings] = lambda: settings
    app.dependency_overrides[get_matching_embedding_provider] = lambda: embedder
    app.dependency_overrides[get_matching_vector_store] = lambda: vector_store
    app.dependency_overrides[get_matching_bm25_store] = lambda: bm25_store
    app.dependency_overrides[get_matching_resume_extraction_provider] = lambda: extractor


def test_matching_api_success_cache_reuse_query_and_privacy(tmp_path: Path) -> None:
    """End-to-end match uses cache, builds structured query, and leaks no PII/paths."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)
    extractor = FakeResumeExtractor()

    jd_id = str(uuid.uuid4())
    _seed_jd(settings, jd_id=jd_id, extracted=_default_extracted_jd(jd_id))

    r_strong = str(uuid.uuid4())
    r_weak = str(uuid.uuid4())

    _seed_resume_chunks(
        vector_store,
        bm25_store,
        embedder,
        r_strong,
        [
            ("skills", "Python, FastAPI, PostgreSQL, Docker, Kubernetes"),
            ("experience", "Designed scalable REST APIs at [ORGANIZATION]. 5 years Python."),
        ],
    )
    _seed_resume_chunks(
        vector_store,
        bm25_store,
        embedder,
        r_weak,
        [
            ("skills", "Excel, PowerPoint"),
            ("experience", "Office coordination and scheduling."),
        ],
    )

    save_structured_resume(
        r_strong,
        Resume(
            resume_id=r_strong,
            full_name="Priya Sharma",
            email="priya.sharma@example.com",
            phone="+91 98765 43210",
            total_experience_years=5.0,
            skills=["Python", "FastAPI", "PostgreSQL", "Docker", "Kubernetes"],
            education=[
                Education(
                    institution="SecretIITUniversity",
                    degree="B.Tech",
                    field_of_study="Computer Science",
                )
            ],
            work_experience=[
                WorkExperience(
                    company="PrivateEmployerCorp",
                    job_title="Backend Engineer",
                    responsibilities=["Design scalable REST APIs"],
                    technologies=["Python", "FastAPI"],
                )
            ],
        ),
        settings=settings,
    )
    save_structured_resume(
        r_weak,
        Resume(
            resume_id=r_weak,
            total_experience_years=1.0,
            skills=["Excel"],
        ),
        settings=settings,
    )

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)
        resp = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"top_k": 5},
        )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["success"] is True
    assert body["job_description_id"] == jd_id
    assert body["retrieval_query_source"] == "structured_jd"
    assert body["result_count"] == 2
    assert body["total_candidates_retrieved"] >= 1
    assert body["skipped_candidates"] == []
    assert "not probabilities" in body["scoring_note"].lower()
    assert body["results"][0]["resume_id"] == r_strong
    assert body["results"][0]["overall_score"] > body["results"][1]["overall_score"]
    # Cached structured resumes must never trigger the LLM extractor.
    assert extractor.calls == []

    # Outbound query must come from structured JD only (no company_name, summary, or footer).
    assert len(embedder.queries) == 1
    query = embedder.queries[0]
    assert "Senior Python Backend Engineer" in query
    assert "FastAPI" in query
    assert "SecretAcmeCorp" not in query
    assert "UNIQUE_SUMMARY_PITCH" not in query
    assert "UNIQUE_BOILERPLATE_FOOTER" not in query

    # Response must never leak PII, employer/institution/company names, raw text, or paths.
    serialized = json.dumps(body)
    for forbidden in (
        "Priya Sharma",
        "priya.sharma@example.com",
        "98765 43210",
        "SecretAcmeCorp",
        "PrivateEmployerCorp",
        "SecretIITUniversity",
        "UNIQUE_BOILERPLATE_FOOTER",
        "UNIQUE_SUMMARY_PITCH",
        "uploads/",
        "processed_resumes",
        "processed_jds",
        str(tmp_path),
    ):
        assert forbidden not in serialized


def test_deterministic_tie_breaking_order(tmp_path: Path) -> None:
    """Ties break by overall_score desc, evidence_coverage desc, then resume_id asc."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)
    extractor = FakeResumeExtractor()

    jd_id = str(uuid.uuid4())
    _seed_jd(
        settings,
        jd_id=jd_id,
        extracted=JobDescription(
            job_description_id=jd_id,
            required_skills=["Python"],
            education_requirements=["Bachelor's in Computer Science"],
        ),
    )

    id_z = "ffffffff-0000-4000-8000-000000000001"
    id_a = "11111111-0000-4000-8000-000000000001"
    id_cov_low = "00000000-0000-4000-8000-000000000001"

    # id_a and id_z have identical resume evidence -> tie broken by resume_id asc (id_a first).
    # id_cov_low has Python + degree (no field) -> lower score/coverage? Ensure same score=0 on skills/edu.
    for rid in (id_z, id_a):
        save_structured_resume(
            rid,
            Resume(
                resume_id=rid,
                skills=["Python"],
                education=[Education(degree="B.Tech", field_of_study="Computer Science")],
            ),
            settings=settings,
        )
    # Candidate with degree only ("Biology" vs missing): use missing degree + field mismatch?
    # Even simpler: verify exact ordering by comparing id_a and id_z directly and
    # checking a candidate missing education has lower coverage when skills tie at 0.
    save_structured_resume(
        id_cov_low,
        Resume(
            resume_id=id_cov_low,
            skills=["Python"],
            education=[],
        ),
        settings=settings,
    )

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)
        resp = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [id_z, id_cov_low, id_a]},
        )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    ordered_ids = [item["resume_id"] for item in resp.json()["results"]]
    assert ordered_ids == [id_a, id_z, id_cov_low]

    # Verify strict tie-break when overall_score is equal AND evidence_coverage differs.
    jd_cov = str(uuid.uuid4())
    _seed_jd(
        settings,
        jd_id=jd_cov,
        extracted=JobDescription(
            job_description_id=jd_cov,
            required_skills=["Python"],
            education_requirements=["Bachelor's in Computer Science"],
        ),
    )
    id_mismatch_cov = "22222222-0000-4000-8000-000000000002"
    id_missing_cov = "00000000-0000-4000-8000-000000000002"
    save_structured_resume(
        id_mismatch_cov,
        Resume(
            resume_id=id_mismatch_cov,
            skills=["Rust"],
            education=[Education(degree="High School", field_of_study="History")],
        ),
        settings=settings,
    )
    save_structured_resume(
        id_missing_cov,
        Resume(
            resume_id=id_missing_cov,
            skills=["Rust"],
            education=[],
        ),
        settings=settings,
    )

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)
        resp2 = client.post(
            f"/api/v1/matching/job-descriptions/{jd_cov}",
            json={"resume_ids": [id_missing_cov, id_mismatch_cov]},
        )
    finally:
        app.dependency_overrides.clear()

    assert resp2.status_code == 200
    r0, r1 = resp2.json()["results"]
    assert r0["overall_score"] == r1["overall_score"] == 0.0
    assert r0["evidence_coverage"] > r1["evidence_coverage"]
    assert r0["resume_id"] == id_mismatch_cov


def test_top_k_section_filter_and_validation(tmp_path: Path) -> None:
    """top_k caps results, section normalizes case/whitespace, invalid payloads fail 422."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)
    extractor = FakeResumeExtractor()

    jd_id = str(uuid.uuid4())
    _seed_jd(
        settings,
        jd_id=jd_id,
        extracted=JobDescription(job_description_id=jd_id, required_skills=["Python"]),
    )
    r1 = str(uuid.uuid4())
    r2 = str(uuid.uuid4())
    _seed_resume_chunks(
        vector_store,
        bm25_store,
        embedder,
        r1,
        [("skills", "Python FastAPI"), ("projects", "Python CLI")],
    )
    _seed_resume_chunks(
        vector_store,
        bm25_store,
        embedder,
        r2,
        [("education", "Python seminar")],
    )
    for rid in (r1, r2):
        save_structured_resume(rid, Resume(resume_id=rid, skills=["Python"]), settings=settings)

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)
        resp = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"top_k": 1, "section": "  Skills  "},
        )
        assert resp.status_code == 200
        data = resp.json()
        assert data["result_count"] == 1
        assert data["results"][0]["resume_id"] == r1
        assert data["results"][0]["retrieval_relevance"]["matching_sections"] == ["skills"]

        # Valid upper boundary top_k=100 is accepted.
        resp_max = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"top_k": 100},
        )
        assert resp_max.status_code == 200
        assert resp_max.json()["result_count"] == 2

        for bad_payload in (
            {"top_k": 0},
            {"top_k": -1},
            {"top_k": 101},
            {"top_k": True},
            {"top_k": False},
            {"top_k": 3.0},
            {"top_k": 3.5},
            {"top_k": "3"},
            {"section": "unknown_section"},
            {"extra_field": "nope"},
        ):
            bad_resp = client.post(
                f"/api/v1/matching/job-descriptions/{jd_id}",
                json=bad_payload,
            )
            assert bad_resp.status_code == 422, f"Expected 422 for payload {bad_payload!r}"
    finally:
        app.dependency_overrides.clear()


def test_store_level_multi_id_filtering_avoids_global_pool_truncation(
    tmp_path: Path,
) -> None:
    """Selected lower-ranked resumes are retrieved directly even with >20 stronger docs."""
    settings = _make_settings(tmp_path, hybrid_candidate_pool_size=20)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)

    # Seed 25 strong distractors (exceeding default pool size 20).
    for _ in range(25):
        distractor = str(uuid.uuid4())
        _seed_resume_chunks(
            vector_store,
            bm25_store,
            embedder,
            distractor,
            [("skills", "Python FastAPI PostgreSQL Docker Kubernetes")],
        )

    sel_a = str(uuid.uuid4())
    sel_b = str(uuid.uuid4())
    _seed_resume_chunks(
        vector_store,
        bm25_store,
        embedder,
        sel_a,
        [("skills", "Python scripting")],
    )
    _seed_resume_chunks(
        vector_store,
        bm25_store,
        embedder,
        sel_b,
        [("skills", "PostgreSQL basics")],
    )

    retrieved = hybrid_search_resumes(
        query_text="Python FastAPI PostgreSQL Docker Kubernetes",
        top_k=5,
        document_ids=[sel_a, sel_b, sel_a],
        settings=settings,
        embedding_provider=embedder,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    assert {c.resume_id for c in retrieved} == {sel_a, sel_b}

    # Empty document_ids and conflicting filters must fail/short-circuit before embed_query.
    embedder.queries.clear()
    assert (
        hybrid_search_resumes(
            query_text="Python",
            top_k=5,
            document_ids=[],
            settings=settings,
            embedding_provider=embedder,
            vector_store=vector_store,
            bm25_store=bm25_store,
        )
        == []
    )
    assert embedder.queries == []

    with pytest.raises(AppException) as conflict_exc:
        hybrid_search_resumes(
            query_text="Python",
            top_k=5,
            document_id=sel_a,
            document_ids=[sel_b],
            settings=settings,
            embedding_provider=embedder,
            vector_store=vector_store,
            bm25_store=bm25_store,
        )
    assert conflict_exc.value.status_code == 400
    assert conflict_exc.value.code == "conflicting_document_filters"
    assert embedder.queries == []


def test_selected_resume_without_retrieval_hit_is_still_scored(tmp_path: Path) -> None:
    """Explicitly selected unindexed candidate is scored with insufficient_evidence retrieval."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)
    extractor = FakeResumeExtractor()

    jd_id = str(uuid.uuid4())
    _seed_jd(settings, jd_id=jd_id, extracted=_default_extracted_jd(jd_id))

    unindexed_id = str(uuid.uuid4())
    save_structured_resume(
        unindexed_id,
        Resume(
            resume_id=unindexed_id,
            skills=["Python", "FastAPI"],
            total_experience_years=5.0,
        ),
        settings=settings,
    )

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)
        resp = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [unindexed_id.upper(), unindexed_id]},
        )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["result_count"] == 1
    assert body["total_candidates_retrieved"] == 0
    item = body["results"][0]
    assert item["resume_id"] == unindexed_id
    assert item["retrieval_relevance"]["status"] == "insufficient_evidence"
    assert item["dimensions"]["retrieval_relevance"]["status"] == "insufficient_evidence"
    assert item["evidence_coverage"] < 1.0


def test_jd_error_states_and_experience_only_jd(tmp_path: Path) -> None:
    """Missing (404), unextracted (409), corrupt (500), unscorable (422), and exp-only JD."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)
    extractor = FakeResumeExtractor()

    unextracted_id = _seed_jd(settings, extracted=None)
    unscorable_id = _seed_jd(
        settings,
        extracted=JobDescription(education_requirements=["Positive mindset"]),
    )
    corrupt_id = str(uuid.uuid4())
    corrupt_path = Path(settings.upload_dir) / "processed_jds" / f"{corrupt_id}.json"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{not-json", encoding="utf-8")

    exp_only_id = _seed_jd(
        settings,
        extracted=JobDescription(required_experience=5.0),
    )

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)

        # Invalid UUID
        bad_uuid = client.post("/api/v1/matching/job-descriptions/not-a-uuid", json={})
        assert bad_uuid.status_code == 400
        assert bad_uuid.json()["error"]["code"] == "invalid_job_description_id"

        # Missing JD
        missing = client.post(
            f"/api/v1/matching/job-descriptions/{uuid.uuid4()}", json={}
        )
        assert missing.status_code == 404
        assert missing.json()["error"]["code"] == "job_description_not_found"

        # Unextracted JD -> 409, zero external calls
        unextracted = client.post(
            f"/api/v1/matching/job-descriptions/{unextracted_id}", json={}
        )
        assert unextracted.status_code == 409
        assert unextracted.json()["error"]["code"] == "job_description_not_extracted"

        # Corrupt JD -> 500
        corrupt = client.post(
            f"/api/v1/matching/job-descriptions/{corrupt_id}", json={}
        )
        assert corrupt.status_code == 500
        assert corrupt.json()["error"]["code"] == "corrupt_jd_artifact"

        # Unscorable JD -> 422, zero external calls
        unscorable = client.post(
            f"/api/v1/matching/job-descriptions/{unscorable_id}", json={}
        )
        assert unscorable.status_code == 422
        assert unscorable.json()["error"]["code"] == "unscorable_job_description"
        assert embedder.queries == []
        assert extractor.calls == []

        # Experience-only JD constructs minimal non-empty query
        exp_resp = client.post(
            f"/api/v1/matching/job-descriptions/{exp_only_id}", json={}
        )
        assert exp_resp.status_code == 200
        assert exp_resp.json()["result_count"] == 0
        assert embedder.queries == ["Experience: 5 years experience"]

        # Empty resume_ids returns 200 with zero provider calls
        embedder.queries.clear()
        empty_sel = client.post(
            f"/api/v1/matching/job-descriptions/{exp_only_id}",
            json={"resume_ids": []},
        )
        assert empty_sel.status_code == 200
        assert empty_sel.json()["result_count"] == 0
        assert embedder.queries == []
        assert extractor.calls == []

        # Invalid resume_id in resume_ids -> 400
        bad_rid = client.post(
            f"/api/v1/matching/job-descriptions/{exp_only_id}",
            json={"resume_ids": ["bad-uuid"]},
        )
        assert bad_rid.status_code == 400
        assert bad_rid.json()["error"]["code"] == "invalid_resume_id"
    finally:
        app.dependency_overrides.clear()


def test_mixed_skips_corrupt_cache_and_anonymized_extraction_boundary(
    tmp_path: Path,
) -> None:
    """Skips missing/corrupt artifacts safely and sends only anonymized text on cache miss."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)

    jd_id = str(uuid.uuid4())
    _seed_jd(settings, jd_id=jd_id, extracted=_default_extracted_jd(jd_id))

    r_ok_uncached = str(uuid.uuid4())
    r_missing = str(uuid.uuid4())
    r_corrupt = str(uuid.uuid4())

    anon_text = (
        "[PERSON]\nEmail: [EMAIL_ADDRESS]\nPhone: [PHONE_NUMBER]\n"
        "MARKER_UNCACHED Skills: Python, FastAPI\nExperience: 5 years.\n"
    )
    _seed_anonymized(settings, r_ok_uncached, anon_text)

    corrupt_path = Path(settings.upload_dir) / "processed_resumes" / f"{r_corrupt}.json"
    corrupt_path.parent.mkdir(parents=True, exist_ok=True)
    corrupt_path.write_text("{bad-json", encoding="utf-8")

    extractor = FakeResumeExtractor(
        payloads={
            "MARKER_UNCACHED": {
                "full_name": "Guessed Name",
                "email": "guess@example.com",
                "phone": "9999999999",
                "total_experience_years": 5.0,
                "skills": ["Python", "FastAPI"],
            }
        }
    )

    _override_deps(settings, embedder, vector_store, bm25_store, extractor)
    try:
        client = TestClient(app)
        resp = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [r_ok_uncached, r_missing, r_corrupt]},
        )
    finally:
        app.dependency_overrides.clear()

    assert resp.status_code == 200
    body = resp.json()
    assert body["result_count"] == 1
    assert body["results"][0]["resume_id"] == r_ok_uncached

    skipped_by_id = {s["resume_id"]: s for s in body["skipped_candidates"]}
    assert set(skipped_by_id.keys()) == {r_missing, r_corrupt}
    assert skipped_by_id[r_missing]["error_code"] == "artifact_not_found"
    assert skipped_by_id[r_corrupt]["error_code"] == "corrupted_processed_resume"
    assert str(tmp_path) not in json.dumps(body["skipped_candidates"])

    # Only the uncached candidate reached the extractor, with anonymized text only.
    assert extractor.calls == [anon_text]
    assert "Guessed Name" not in json.dumps(body)


def test_all_artifact_failures_return_200_and_all_llm_failures_propagate(
    tmp_path: Path,
) -> None:
    """All artifact skips -> 200; all LLM provider failures -> 502/503; unexpected errors bubble."""
    settings = _make_settings(tmp_path)
    embedder = CapturingEmbeddingProvider(dimensions=32)
    vector_store = ChromaVectorStore(settings=settings)
    bm25_store = BM25Store(settings=settings)

    jd_id = str(uuid.uuid4())
    _seed_jd(settings, jd_id=jd_id, extracted=_default_extracted_jd(jd_id))

    r1 = str(uuid.uuid4())
    r2 = str(uuid.uuid4())
    _seed_anonymized(settings, r1, "Skills: Python FastAPI")
    _seed_anonymized(settings, r2, "Skills: Python PostgreSQL")

    # 1. All missing artifacts -> 200 with skipped_candidates
    _override_deps(settings, embedder, vector_store, bm25_store, FakeResumeExtractor())
    try:
        client = TestClient(app)
        resp_missing = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [str(uuid.uuid4())]},
        )
    finally:
        app.dependency_overrides.clear()
    assert resp_missing.status_code == 200
    assert resp_missing.json()["result_count"] == 0
    assert len(resp_missing.json()["skipped_candidates"]) == 1

    # 2. All LLM provider errors -> propagate sanitized 502
    secret_502 = "SECRET_BODY_502"
    failing_502 = FakeResumeExtractor(
        error=AppException(
            message=f"Provider down {secret_502} path={tmp_path}\\secret.json groq_key=sk-test",
            status_code=502,
            code="llm_provider_error",
        )
    )
    _override_deps(settings, embedder, vector_store, bm25_store, failing_502)
    try:
        client = TestClient(app)
        resp_502 = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [r1, r2]},
        )
    finally:
        app.dependency_overrides.clear()
    assert resp_502.status_code == 502
    assert resp_502.json()["error"]["code"] == "llm_provider_error"
    body_502 = json.dumps(resp_502.json())
    assert secret_502 not in body_502
    assert "sk-test" not in body_502
    assert "secret.json" not in body_502
    assert str(tmp_path).replace("\\", "\\\\") not in body_502
    assert str(tmp_path) not in body_502

    # 3. All LLM unconfigured -> propagate sanitized 503
    secret_503 = "SECRET_BODY_503"
    failing_503 = FakeResumeExtractor(
        error=AppException(
            message=f"Unconfigured {secret_503} path={tmp_path}\\config.env",
            status_code=503,
            code="llm_provider_unconfigured",
        )
    )
    _override_deps(settings, embedder, vector_store, bm25_store, failing_503)
    try:
        client = TestClient(app)
        resp_503 = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [r1]},
        )
    finally:
        app.dependency_overrides.clear()
    assert resp_503.status_code == 503
    assert resp_503.json()["error"]["code"] == "llm_provider_unconfigured"
    body_503 = json.dumps(resp_503.json())
    assert secret_503 not in body_503
    assert "config.env" not in body_503
    assert str(tmp_path).replace("\\", "\\\\") not in body_503
    assert str(tmp_path) not in body_503

    # 4. Unexpected programming error must NOT be swallowed into skipped_candidates.
    unexpected = FakeResumeExtractor(error=RuntimeError("boom"))
    _override_deps(settings, embedder, vector_store, bm25_store, unexpected)
    try:
        client = TestClient(app, raise_server_exceptions=False)
        resp_500 = client.post(
            f"/api/v1/matching/job-descriptions/{jd_id}",
            json={"resume_ids": [r1]},
        )
    finally:
        app.dependency_overrides.clear()
    assert resp_500.status_code == 500
    assert resp_500.json()["error"]["code"] == "internal_server_error"
    assert "boom" not in json.dumps(resp_500.json())
