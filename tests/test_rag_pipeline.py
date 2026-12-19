"""End-to-end tests for anonymized RAG indexing, retrieval, privacy, and re-indexing."""

import json
from pathlib import Path
import uuid

from fastapi.testclient import TestClient
import httpx
from openai import OpenAIError
import pymupdf
import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.main import create_app
from backend.models.pii import PIIAnonymizationResult
from backend.rag.embeddings import FakeEmbeddingProvider, JinaEmbeddingProvider
from backend.rag.indexing_service import index_anonymized_resume, index_job_description
from backend.rag.retrieval_service import (
    search_resumes_for_job_description,
    search_similar_chunks,
)
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import save_anonymized_resume
from backend.services.resume_extraction_service import extract_structured_resume_by_id
from backend.services.resume_storage_service import delete_structured_resume


class _SpyEmbeddingProvider(FakeEmbeddingProvider):
    """Deterministic embedder that records all texts sent to it."""

    def __init__(self, dimensions: int = 64) -> None:
        super().__init__(dimensions=dimensions)
        self.embedded_batches: list[list[str]] = []

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        self.embedded_batches.append(list(texts))
        return super().embed_documents(texts)


class _FailingEmbeddingProvider(FakeEmbeddingProvider):
    """Embedder that simulates a hosted provider failure."""

    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        raise AppException(
            message="Simulated provider outage",
            status_code=502,
            code="embedding_provider_error",
        )


def _settings_for(tmp_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "upload_dir": str(tmp_path),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "chroma_collection_name": "ragcruiter_test",
        "bm25_persist_dir": str(tmp_path / "bm25"),
        "embedding_dimensions": 64,
        "chunk_size_chars": 1200,
        "chunk_overlap_chars": 180,
    }
    defaults.update(overrides)
    return Settings(**defaults)  # type: ignore[arg-type]


def _make_pdf_bytes(text: str) -> bytes:
    doc = pymupdf.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def test_end_to_end_privacy_and_semantic_retrieval(tmp_path: Path) -> None:
    """Raw PII never reaches embedder or ChromaDB; JD query retrieves anonymized resume."""
    settings = _settings_for(tmp_path)
    client = TestClient(create_app(app_settings=settings))

    raw_email = "rohan.verma@example.com"
    raw_phone = "+91 9876543210"
    pdf_bytes = _make_pdf_bytes(
        f"Rohan Verma\nEmail: {raw_email}\nPhone: {raw_phone}\n\n"
        "Skills:\nPython, FastAPI, PostgreSQL, Docker\n\n"
        "Experience:\nBuilt high-throughput REST APIs with FastAPI."
    )

    upload_res = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    resume_id = upload_res.json()["resume_id"]

    spy_embedder = _SpyEmbeddingProvider(dimensions=64)
    store = ChromaVectorStore(settings=settings)

    index_result = index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=spy_embedder,
        vector_store=store,
    )
    assert index_result.chunks_indexed >= 1

    # Raw PII never reached the embedding provider
    all_sent_text = "\n".join(t for batch in spy_embedder.embedded_batches for t in batch)
    assert raw_email not in all_sent_text
    assert raw_phone not in all_sent_text

    # Index a JD and search resumes for it
    jd_id = str(uuid.uuid4())
    jd_text = "Requirements:\nLooking for Python FastAPI PostgreSQL engineer."
    index_job_description(
        jd_id=jd_id,
        jd_text=jd_text,
        settings=settings,
        embedding_provider=spy_embedder,
        vector_store=store,
    )

    matches = search_resumes_for_job_description(
        jd_text="Python FastAPI PostgreSQL",
        top_k=3,
        settings=settings,
        embedding_provider=spy_embedder,
        vector_store=store,
    )
    assert len(matches) >= 1
    assert all(m.document_type == "resume" for m in matches)
    assert any(m.document_id == resume_id for m in matches)
    for match in matches:
        assert raw_email not in match.text
        assert raw_phone not in match.text


def test_reindex_cleans_up_obsolete_chunks(tmp_path: Path) -> None:
    """Re-indexing a shorter version of a resume deletes stale trailing chunks."""
    settings = _settings_for(
        tmp_path, chunk_size_chars=120, chunk_overlap_chars=20
    )
    embedder = FakeEmbeddingProvider(dimensions=64)
    store = ChromaVectorStore(settings=settings)
    resume_id = str(uuid.uuid4())

    long_artifact = PIIAnonymizationResult(
        anonymized_text=(
            "Skills:\nPython FastAPI Docker Kubernetes PostgreSQL Redis\n\n"
            "Experience:\n" + ("Built distributed APIs and services. " * 6)
        ),
        detected_entity_types=[],
        detection_count=0,
        original_character_count=300,
        anonymized_character_count=300,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, long_artifact, settings=settings)

    first = index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    assert first.chunks_indexed >= 3
    assert first.obsolete_chunks_deleted == 0

    short_artifact = PIIAnonymizationResult(
        anonymized_text="Skills:\nPython FastAPI",
        detected_entity_types=[],
        detection_count=0,
        original_character_count=22,
        anonymized_character_count=22,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, short_artifact, settings=settings)

    second = index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    assert second.chunks_indexed == 1
    assert second.obsolete_chunks_deleted == first.chunks_indexed - 1
    assert store.get_existing_chunk_ids(resume_id, "resume") == [
        f"resume:{resume_id}:0"
    ]


def test_provider_failure_preserves_existing_indexed_chunks(tmp_path: Path) -> None:
    """If embedding generation fails during re-indexing, existing chunks stay intact."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    store = ChromaVectorStore(settings=settings)
    resume_id = str(uuid.uuid4())

    artifact = PIIAnonymizationResult(
        anonymized_text="Skills:\nPython, FastAPI, PostgreSQL",
        detected_entity_types=[],
        detection_count=0,
        original_character_count=36,
        anonymized_character_count=36,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, artifact, settings=settings)

    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    before_ids = store.get_existing_chunk_ids(resume_id, "resume")
    assert len(before_ids) == 1

    with pytest.raises(AppException) as exc_info:
        index_anonymized_resume(
            resume_id=resume_id,
            settings=settings,
            embedding_provider=_FailingEmbeddingProvider(dimensions=64),
            vector_store=store,
        )

    assert exc_info.value.status_code == 502
    assert store.get_existing_chunk_ids(resume_id, "resume") == before_ids


def test_empty_resume_text_does_not_delete_existing_chunks(tmp_path: Path) -> None:
    """Empty anonymized resume text is rejected and preserves existing chunks."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    store = ChromaVectorStore(settings=settings)
    resume_id = str(uuid.uuid4())

    valid_artifact = PIIAnonymizationResult(
        anonymized_text="Skills:\nPython, FastAPI, PostgreSQL",
        detected_entity_types=[],
        detection_count=0,
        original_character_count=36,
        anonymized_character_count=36,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, valid_artifact, settings=settings)
    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    existing_ids = store.get_existing_chunk_ids(resume_id, "resume")
    assert len(existing_ids) == 1

    empty_artifact = PIIAnonymizationResult(
        anonymized_text="",
        detected_entity_types=[],
        detection_count=0,
        original_character_count=0,
        anonymized_character_count=0,
        status="empty_input",
    )
    save_anonymized_resume(resume_id, empty_artifact, settings=settings)

    with pytest.raises(AppException) as exc_info:
        index_anonymized_resume(
            resume_id=resume_id,
            settings=settings,
            embedding_provider=embedder,
            vector_store=store,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "empty_input"
    assert store.get_existing_chunk_ids(resume_id, "resume") == existing_ids


def test_whitespace_jd_text_does_not_delete_existing_chunks(tmp_path: Path) -> None:
    """Whitespace-only JD text is rejected and preserves existing indexed JD chunks."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    store = ChromaVectorStore(settings=settings)
    jd_id = str(uuid.uuid4())

    index_job_description(
        jd_id=jd_id,
        jd_text="Requirements:\nPython, FastAPI, PostgreSQL",
        settings=settings,
        embedding_provider=embedder,
        vector_store=store,
    )
    existing_ids = store.get_existing_chunk_ids(jd_id, "job_description")
    assert len(existing_ids) == 1

    with pytest.raises(AppException) as exc_info:
        index_job_description(
            jd_id=jd_id,
            jd_text="   \n\t  ",
            settings=settings,
            embedding_provider=embedder,
            vector_store=store,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "empty_input"
    assert store.get_existing_chunk_ids(jd_id, "job_description") == existing_ids


@pytest.mark.parametrize(
    ("query_text", "top_k", "expected_code"),
    [
        ("", 5, "empty_input"),
        ("   \n\t  ", 5, "empty_input"),
        ("Python FastAPI", 0, "invalid_top_k"),
        ("Python FastAPI", -3, "invalid_top_k"),
    ],
)
def test_search_similar_chunks_rejects_invalid_inputs_before_provider(
    tmp_path: Path,
    query_text: str,
    top_k: int,
    expected_code: str,
) -> None:
    """Invalid query_text or top_k is rejected with 400 before calling the embedder."""

    class _QuerySpyEmbedder(FakeEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__(dimensions=64)
            self.query_calls = 0

        def embed_query(self, text: str) -> list[float]:
            self.query_calls += 1
            return super().embed_query(text)

    spy = _QuerySpyEmbedder()
    store = ChromaVectorStore(settings=_settings_for(tmp_path))

    with pytest.raises(AppException) as exc_info:
        search_similar_chunks(
            query_text=query_text,
            top_k=top_k,
            settings=_settings_for(tmp_path),
            embedding_provider=spy,
            vector_store=store,
        )

    assert exc_info.value.status_code == 400
    assert exc_info.value.code == expected_code
    assert spy.query_calls == 0


def test_jina_embedding_provider_boundary_receives_only_anonymized_text(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """Outbound Jina HTTP payload contains anonymized text only; errors never leak PII."""
    settings = _settings_for(
        tmp_path,
        jina_api_key="jina_boundary_secret",
        embedding_dimensions=8,
    )
    client = TestClient(create_app(app_settings=settings))

    raw_pii = ("Rohan Verma", "rohan.verma@example.com", "98765-43210", "Bengaluru")
    pdf_bytes = _make_pdf_bytes(
        "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 98765-43210\n"
        "Location: Bengaluru\n\nSkills:\nPython, FastAPI, PostgreSQL"
    )
    upload_res = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    resume_id = upload_res.json()["resume_id"]

    outbound_payloads: list[dict[str, object]] = []

    def ok_handler(request: httpx.Request) -> httpx.Response:
        body = json.loads(request.content.decode("utf-8"))
        outbound_payloads.append(body)
        return httpx.Response(
            200,
            json={
                "data": [
                    {"index": i, "embedding": [0.1] * 8}
                    for i in range(len(body["input"]))
                ]
            },
        )

    jina_provider = JinaEmbeddingProvider(
        settings=settings, transport=httpx.MockTransport(ok_handler)
    )
    store = ChromaVectorStore(settings=settings)
    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=jina_provider,
        vector_store=store,
    )

    assert len(outbound_payloads) == 1
    sent_text = "\n".join(outbound_payloads[0]["input"])  # type: ignore[arg-type]
    for secret in raw_pii:
        assert secret not in sent_text
    assert "Python, FastAPI, PostgreSQL" in sent_text

    # Provider error must not leak raw or anonymized text into logs or exception message
    failing_provider = JinaEmbeddingProvider(
        settings=settings,
        transport=httpx.MockTransport(
            lambda req: httpx.Response(500, json={"error": "upstream failure"})
        ),
    )
    with pytest.raises(AppException) as exc_info:
        index_anonymized_resume(
            resume_id=resume_id,
            settings=settings,
            embedding_provider=failing_provider,
            vector_store=store,
        )

    logs = capsys.readouterr().out
    for secret in raw_pii + ("Python, FastAPI, PostgreSQL",):
        assert secret not in exc_info.value.message
        assert secret not in logs


def test_llm_extraction_provider_boundary_receives_only_anonymized_text(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Outbound LLM extraction messages contain anonymized text only; errors stay sanitized."""
    settings = _settings_for(tmp_path, groq_api_key="groq_boundary_secret")
    client = TestClient(create_app(app_settings=settings))

    raw_pii = ("Rohan Verma", "rohan.verma@example.com", "98765-43210", "Bengaluru")
    pdf_bytes = _make_pdf_bytes(
        "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 98765-43210\n"
        "Location: Bengaluru\n\nSkills:\nPython, FastAPI, PostgreSQL"
    )
    upload_res = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )
    assert upload_res.status_code == 201
    resume_id = upload_res.json()["resume_id"]

    captured_messages: list[list[dict[str, str]]] = []

    class _FakeCompletions:
        def create(self, **kwargs: object) -> object:
            messages = kwargs["messages"]
            captured_messages.append(messages)  # type: ignore[arg-type]

            class _Msg:
                content = json.dumps({"skills": ["Python", "FastAPI", "PostgreSQL"]})

            class _Choice:
                message = _Msg()

            class _Resp:
                choices = [_Choice()]

            return _Resp()

    class _FakeChat:
        completions = _FakeCompletions()

    class _FakeOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.chat = _FakeChat()

    monkeypatch.setattr(
        "backend.services.resume_extraction_service.OpenAI", _FakeOpenAI
    )

    resume = extract_structured_resume_by_id(resume_id=resume_id, settings=settings)
    assert resume.skills == ["Python", "FastAPI", "PostgreSQL"]
    assert len(captured_messages) == 1
    user_prompt = captured_messages[0][1]["content"]
    for secret in raw_pii:
        assert secret not in user_prompt
    assert "Python, FastAPI, PostgreSQL" in user_prompt

    # Provider error must not leak resume content in logs or exception messages
    class _FailingCompletions:
        def create(self, **kwargs: object) -> object:
            raise OpenAIError("Upstream error")

    class _FailingChat:
        completions = _FailingCompletions()

    class _FailingOpenAI:
        def __init__(self, **kwargs: object) -> None:
            self.chat = _FailingChat()

    # Clear cached structured artifact so the second call exercises the failing provider path.
    delete_structured_resume(resume_id=resume_id, settings=settings)

    monkeypatch.setattr(
        "backend.services.resume_extraction_service.OpenAI", _FailingOpenAI
    )
    with pytest.raises(AppException) as exc_info:
        extract_structured_resume_by_id(resume_id=resume_id, settings=settings)

    logs = capsys.readouterr().out
    for secret in raw_pii + ("Python, FastAPI, PostgreSQL",):
        assert secret not in exc_info.value.message
        assert secret not in logs
      