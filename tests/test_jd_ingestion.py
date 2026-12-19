"""Tests for job description storage and ingestion services."""

from __future__ import annotations

import asyncio
import io
import uuid
from pathlib import Path

import fitz
import pytest
from docx import Document
from fastapi import UploadFile

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.models.job_description import JobDescription, StoredJobDescription
from backend.models.pii import PIIAnonymizationResult
from backend.rag.bm25_store import BM25Store
from backend.rag.chunker import chunk_text
from backend.rag.embeddings import FakeEmbeddingProvider
from backend.rag.indexing_service import index_anonymized_resume, reconcile_indexes
from backend.rag.retrieval_service import hybrid_search_resumes
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import save_anonymized_resume
from backend.services.jd_ingestion_service import ingest_job_description
from backend.services.jd_storage_service import (
    delete_job_description,
    get_job_description,
    save_job_description,
    update_job_description,
    validate_jd_id,
)


def _make_settings(tmp_path: Path, **overrides) -> Settings:
    defaults = {
        "upload_dir": str(tmp_path / "uploads"),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "bm25_persist_dir": str(tmp_path / "bm25"),
        "max_upload_size_bytes": 1024 * 1024,
        "embedding_dimensions": 16,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_pdf_bytes(text: str) -> bytes:
    doc = fitz.open()
    page = doc.new_page()
    page.insert_text((72, 72), text)
    data = doc.tobytes()
    doc.close()
    return data


def _make_docx_bytes(text: str) -> bytes:
    doc = Document()
    for line in text.splitlines():
        doc.add_paragraph(line)
    buf = io.BytesIO()
    doc.save(buf)
    return buf.getvalue()


def _make_upload(filename: str, content: bytes) -> UploadFile:
    return UploadFile(filename=filename, file=io.BytesIO(content))


SAMPLE_JD_TEXT = (
    "Senior Backend Engineer\n"
    "Company: Acme Robotics Pvt Ltd\n"
    "Location: Bengaluru, India\n"
    "Contact HR: recruiting@acmerobotics.com or +91 98765 43210\n"
    "Requirements:\n"
    "- 4+ years experience with Python, FastAPI, PostgreSQL, Snowflake, and LangChain.\n"
    "- Strong communication and system design skills.\n"
)


def test_jd_storage_crud_and_validation(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    jd_id = str(uuid.uuid4())
    artifact = StoredJobDescription(
        job_description_id=jd_id,
        file_type="txt",
        size_bytes=120,
        character_count=100,
        processed_text="Sample processed JD text",
        redacted_entity_types=["EMAIL_ADDRESS"],
        redaction_count=1,
    )

    saved = save_job_description(artifact, settings=settings)
    assert saved.job_description_id == jd_id

    with pytest.raises(AppException) as dup_exc:
        save_job_description(artifact, settings=settings)
    assert dup_exc.value.status_code == 409

    loaded = get_job_description(jd_id, settings=settings)
    assert loaded.processed_text == "Sample processed JD text"
    assert loaded.extracted is None

    updated_artifact = loaded.model_copy(
        update={
            "extracted": JobDescription(
                job_description_id=jd_id,
                job_title="Senior Backend Engineer",
                required_skills=["Python", "FastAPI"],
            )
        }
    )
    update_job_description(updated_artifact, settings=settings)
    reloaded = get_job_description(jd_id, settings=settings)
    assert reloaded.extracted is not None
    assert reloaded.extracted.job_title == "Senior Backend Engineer"

    assert delete_job_description(jd_id, settings=settings) is True
    assert delete_job_description(jd_id, settings=settings) is False

    with pytest.raises(AppException) as missing_exc:
        get_job_description(jd_id, settings=settings)
    assert missing_exc.value.status_code == 404


def test_jd_storage_invalid_uuid_and_corrupt_json(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    with pytest.raises(AppException) as exc:
        validate_jd_id("not-a-uuid")
    assert exc.value.status_code == 400

    jd_id = str(uuid.uuid4())
    bad_path = Path(settings.upload_dir) / "processed_jds" / f"{jd_id}.json"
    bad_path.parent.mkdir(parents=True, exist_ok=True)
    bad_path.write_text("{corrupt-json", encoding="utf-8")

    with pytest.raises(AppException) as corrupt_exc:
        get_job_description(jd_id, settings=settings)
    assert corrupt_exc.value.status_code == 500
    assert corrupt_exc.value.code == "corrupt_jd_artifact"


def test_ingest_txt_pdf_docx_and_contact_redaction(tmp_path: Path, caplog) -> None:
    settings = _make_settings(tmp_path)
    provider = FakeEmbeddingProvider(dimensions=16)

    uploads = [
        ("jd.txt", SAMPLE_JD_TEXT.encode("utf-8"), "txt"),
        ("jd.pdf", _make_pdf_bytes(SAMPLE_JD_TEXT), "pdf"),
        ("jd.docx", _make_docx_bytes(SAMPLE_JD_TEXT), "docx"),
    ]

    with caplog.at_level("INFO"):
        for filename, payload, expected_type in uploads:
            response = asyncio.run(
                ingest_job_description(
                    _make_upload(filename, payload),
                    settings=settings,
                    embedding_provider=provider,
                )
            )
            assert response.success is True
            assert response.file_type == expected_type
            assert response.size_bytes == len(payload)
            assert response.character_count > 0

            stored = get_job_description(response.job_description_id, settings=settings)
            assert "recruiting@acmerobotics.com" not in stored.processed_text
            assert "98765 43210" not in stored.processed_text
            assert "[EMAIL_ADDRESS]" in stored.processed_text
            assert "[PHONE_NUMBER]" in stored.processed_text
            # Company name, location, title, and skills must be preserved.
            assert "Acme Robotics Pvt Ltd" in stored.processed_text
            assert "Bengaluru, India" in stored.processed_text
            assert "Senior Backend Engineer" in stored.processed_text
            assert "Snowflake" in stored.processed_text
            assert "LangChain" in stored.processed_text

            raw_file = Path(settings.upload_dir) / "job_descriptions" / f"{response.job_description_id}.{expected_type}"
            assert raw_file.is_file()

    assert "recruiting@acmerobotics.com" not in caplog.text
    assert "Acme Robotics" not in caplog.text


def test_ingest_rejects_invalid_files_and_cleans_up(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path, max_upload_size_bytes=200)
    provider = FakeEmbeddingProvider(dimensions=16)

    # Unsupported extension
    with pytest.raises(AppException) as ext_exc:
        asyncio.run(ingest_job_description(_make_upload("jd.md", b"# JD"), settings=settings, embedding_provider=provider))
    assert ext_exc.value.status_code == 400

    # Oversized upload
    with pytest.raises(AppException) as size_exc:
        asyncio.run(ingest_job_description(_make_upload("jd.txt", b"a" * 201), settings=settings, embedding_provider=provider))
    assert size_exc.value.status_code == 413

    # NUL byte in TXT
    with pytest.raises(AppException) as nul_exc:
        asyncio.run(ingest_job_description(_make_upload("jd.txt", b"Hello\x00World"), settings=settings, embedding_provider=provider))
    assert nul_exc.value.status_code == 400

    # Invalid UTF-8 in TXT
    with pytest.raises(AppException) as utf_exc:
        asyncio.run(ingest_job_description(_make_upload("jd.txt", b"\xff\xfe\xfd"), settings=settings, embedding_provider=provider))
    assert utf_exc.value.status_code == 400

    # Invalid PDF signature
    with pytest.raises(AppException) as sig_exc:
        asyncio.run(ingest_job_description(_make_upload("jd.pdf", b"not a pdf"), settings=settings, embedding_provider=provider))
    assert sig_exc.value.status_code == 422

    # Empty TXT
    with pytest.raises(AppException) as empty_exc:
        asyncio.run(ingest_job_description(_make_upload("jd.txt", b"   \n\t  "), settings=settings, embedding_provider=provider))
    assert empty_exc.value.status_code == 422

    # Verify no partial raw files or processed artifacts remain
    raw_dir = Path(settings.upload_dir) / "job_descriptions"
    proc_dir = Path(settings.upload_dir) / "processed_jds"
    assert list(raw_dir.glob("*")) == []
    assert list(proc_dir.glob("*.json")) == []


def test_ingest_cleans_up_raw_and_artifact_when_indexing_fails(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)

    class FailingEmbeddingProvider:
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise AppException(status_code=503, code="embedding_failed", message="Provider unavailable.")

        def embed_query(self, text: str) -> list[float]:
            raise NotImplementedError

    with pytest.raises(AppException) as exc:
        asyncio.run(
            ingest_job_description(
                _make_upload("jd.txt", SAMPLE_JD_TEXT.encode("utf-8")),
                settings=settings,
                embedding_provider=FailingEmbeddingProvider(),
            )
        )
    assert exc.value.code == "embedding_failed"

    raw_dir = Path(settings.upload_dir) / "job_descriptions"
    proc_dir = Path(settings.upload_dir) / "processed_jds"
    assert list(raw_dir.glob("*")) == []
    assert list(proc_dir.glob("*.json")) == []


def test_ingest_rejects_corrupted_pdf_body_and_corrupted_docx(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    provider = FakeEmbeddingProvider(dimensions=16)

    # Valid %PDF- header with corrupted body
    with pytest.raises(AppException) as pdf_exc:
        asyncio.run(
            ingest_job_description(
                _make_upload("corrupt.pdf", b"%PDF-1.4\n%%%corrupt-stream-data"),
                settings=settings,
                embedding_provider=provider,
            )
        )
    assert pdf_exc.value.status_code == 422

    # Valid ZIP/DOCX PK header with corrupted archive
    with pytest.raises(AppException) as docx_exc:
        asyncio.run(
            ingest_job_description(
                _make_upload("corrupt.docx", b"PK\x03\x04corrupted-docx-bytes"),
                settings=settings,
                embedding_provider=provider,
            )
        )
    assert docx_exc.value.status_code == 422

    assert list((Path(settings.upload_dir) / "job_descriptions").glob("*")) == []
    assert list((Path(settings.upload_dir) / "processed_jds").glob("*.json")) == []


def test_partial_chroma_and_bm25_failures_roll_back_journal_and_keep_resumes(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    provider = FakeEmbeddingProvider(dimensions=16)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)

    # Pre-index an unrelated resume to verify it remains unaffected
    resume_id = str(uuid.uuid4())
    save_anonymized_resume(
        resume_id=resume_id,
        pii_result=PIIAnonymizationResult(
            anonymized_text="Experience\nBuilt FastAPI and Python services.",
            detected_entity_types=[],
            detection_count=0,
            original_character_count=46,
            anonymized_character_count=46,
            status="no_pii_detected",
        ),
        settings=settings,
    )
    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )

    # 1. Partial ChromaDB failure
    class FailingChromaStore(ChromaVectorStore):
        def upsert_chunks(self, chunks, embeddings):
            raise AppException(message="chroma down", status_code=500, code="vector_store_error")

    with pytest.raises(AppException) as chroma_exc:
        asyncio.run(
            ingest_job_description(
                _make_upload("jd.txt", SAMPLE_JD_TEXT.encode("utf-8")),
                settings=settings,
                embedding_provider=provider,
                vector_store=FailingChromaStore(settings=settings),
                bm25_store=b_store,
            )
        )
    assert chroma_exc.value.code == "vector_store_error"
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    # 2. Partial BM25 failure after ChromaDB upsert succeeds
    class FailingBM25Store(BM25Store):
        def upsert_chunks(self, chunks):
            raise AppException(message="bm25 down", status_code=500, code="bm25_store_error")

    with pytest.raises(AppException) as bm25_exc:
        asyncio.run(
            ingest_job_description(
                _make_upload("jd.txt", SAMPLE_JD_TEXT.encode("utf-8")),
                settings=settings,
                embedding_provider=provider,
                vector_store=v_store,
                bm25_store=FailingBM25Store(settings=settings),
            )
        )
    assert bm25_exc.value.code == "bm25_store_error"
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    # 3. Incomplete journal ops must be rolled_back and reconciliation must not recreate JD chunks
    assert b_store.get_incomplete_journal_ops() == []
    jd_ops = b_store.get_journal_ops(document_type="job_description")
    assert len(jd_ops) == 2
    assert all(op["state"] == "rolled_back" for op in jd_ops)

    totals = reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)
    assert totals["incomplete_ops_failed"] == 0
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    # 4. Existing resume remains indexed and retrievable
    resumes = hybrid_search_resumes(
        query_text="FastAPI Python",
        top_k=5,
        settings=settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert len(resumes) == 1
    assert resumes[0].resume_id == resume_id


def test_rollback_pending_on_delete_failures_and_recovery(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    provider = FakeEmbeddingProvider(dimensions=16)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)

    # Pre-index an unrelated resume to verify it remains intact throughout rollback recovery
    resume_id = str(uuid.uuid4())
    save_anonymized_resume(
        resume_id=resume_id,
        pii_result=PIIAnonymizationResult(
            anonymized_text="Experience\nBuilt FastAPI and Python services.",
            detected_entity_types=[],
            detection_count=0,
            original_character_count=46,
            anonymized_character_count=46,
            status="no_pii_detected",
        ),
        settings=settings,
    )
    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )

    class FailBM25UpsertAndChromaDelete(ChromaVectorStore):
        def delete_document_chunks(self, document_id: str, document_type=None) -> int:
            raise AppException(message="chroma delete down", status_code=500, code="vector_store_error")

    class FailBM25Upsert(BM25Store):
        def upsert_chunks(self, chunks):
            raise AppException(message="bm25 upsert down", status_code=500, code="bm25_store_error")

    class FailBM25UpsertAndDelete(BM25Store):
        def upsert_chunks(self, chunks):
            raise AppException(message="bm25 upsert down", status_code=500, code="bm25_store_error")

        def delete_document_chunks(self, document_id: str, document_type=None) -> int:
            raise AppException(message="bm25 delete down", status_code=500, code="bm25_store_error")

    # Case A: ChromaDB deletion fails during rollback -> rollback_pending -> recovered by reconcile_indexes
    with pytest.raises(AppException):
        asyncio.run(
            ingest_job_description(
                _make_upload("jd_a.txt", SAMPLE_JD_TEXT.encode("utf-8")),
                settings=settings,
                embedding_provider=provider,
                vector_store=FailBM25UpsertAndChromaDelete(settings=settings),
                bm25_store=FailBM25Upsert(settings=settings),
            )
        )
    pending_ops = b_store.get_incomplete_journal_ops()
    assert len(pending_ops) == 1
    assert pending_ops[0]["state"] == "rollback_pending"
    jd_a_id = str(pending_ops[0]["document_id"])

    rec_a = reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)
    assert rec_a["incomplete_ops_resolved"] == 1
    assert rec_a["incomplete_ops_failed"] == 0
    assert b_store.get_incomplete_journal_ops() == []
    assert b_store.get_journal_ops(document_id=jd_a_id, document_type="job_description")[0]["state"] == "rolled_back"
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    # Case B: BM25 deletion fails during rollback -> rollback_pending -> recovered by reconcile_indexes
    with pytest.raises(AppException):
        asyncio.run(
            ingest_job_description(
                _make_upload("jd_b.txt", SAMPLE_JD_TEXT.encode("utf-8")),
                settings=settings,
                embedding_provider=provider,
                vector_store=v_store,
                bm25_store=FailBM25UpsertAndDelete(settings=settings),
            )
        )
    pending_ops = b_store.get_incomplete_journal_ops()
    assert len(pending_ops) == 1
    assert pending_ops[0]["state"] == "rollback_pending"
    jd_b_id = str(pending_ops[0]["document_id"])

    rec_b = reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)
    assert rec_b["incomplete_ops_resolved"] == 1
    assert b_store.get_incomplete_journal_ops() == []
    assert b_store.get_journal_ops(document_id=jd_b_id, document_type="job_description")[0]["state"] == "rolled_back"

    # Case C: Both ChromaDB and BM25 deletion fail -> remains rollback_pending on failed retry -> succeeds on healthy retry
    with pytest.raises(AppException):
        asyncio.run(
            ingest_job_description(
                _make_upload("jd_c.txt", SAMPLE_JD_TEXT.encode("utf-8")),
                settings=settings,
                embedding_provider=provider,
                vector_store=FailBM25UpsertAndChromaDelete(settings=settings),
                bm25_store=FailBM25UpsertAndDelete(settings=settings),
            )
        )
    pending_ops = b_store.get_incomplete_journal_ops()
    assert len(pending_ops) == 1
    assert pending_ops[0]["state"] == "rollback_pending"
    jd_c_id = str(pending_ops[0]["document_id"])

    rec_fail = reconcile_indexes(
        settings=settings,
        vector_store=FailBM25UpsertAndChromaDelete(settings=settings),
        bm25_store=FailBM25UpsertAndDelete(settings=settings),
    )
    assert rec_fail["incomplete_ops_failed"] == 1
    assert b_store.get_journal_ops(document_id=jd_c_id, document_type="job_description")[0]["state"] == "rollback_pending"

    rec_ok = reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)
    assert rec_ok["incomplete_ops_resolved"] == 1
    assert rec_ok["incomplete_ops_failed"] == 0
    assert b_store.get_incomplete_journal_ops() == []
    assert b_store.get_journal_ops(document_id=jd_c_id, document_type="job_description")[0]["state"] == "rolled_back"
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    # Verify existing resume chunks remained intact throughout all rollback recoveries
    resumes = hybrid_search_resumes(
        query_text="FastAPI Python",
        top_k=5,
        settings=settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert len(resumes) == 1
    assert resumes[0].resume_id == resume_id


def test_reconcile_rollback_pending_precedes_ordinary_incomplete_ops(tmp_path: Path) -> None:
    settings = _make_settings(tmp_path)
    provider = FakeEmbeddingProvider(dimensions=16)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)

    # Pre-index an unrelated resume to verify it remains intact.
    resume_id = str(uuid.uuid4())
    save_anonymized_resume(
        resume_id=resume_id,
        pii_result=PIIAnonymizationResult(
            anonymized_text="Experience\nBuilt FastAPI and Python services.",
            detected_entity_types=[],
            detection_count=0,
            original_character_count=46,
            anonymized_character_count=46,
            status="no_pii_detected",
        ),
        settings=settings,
    )
    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )

    jd_id = str(uuid.uuid4())
    chunks = chunk_text(
        text="Requirements\nFastAPI PostgreSQL Python engineer.",
        document_id=jd_id,
        document_type="job_description",
        chunk_size_chars=1200,
        chunk_overlap_chars=180,
    )
    embeddings = provider.embed_documents([c.text for c in chunks])
    v_store.upsert_chunks(chunks, embeddings)
    target_ids = [c.chunk_id for c in chunks]
    obsolete_ids = [f"job_description:{jd_id}:99"]

    # Seed a genuinely successful historical operation, then ordinary incomplete op BEFORE,
    # rollback_pending in MIDDLE, and ordinary incomplete op AFTER.
    b_store.record_journal_op(
        op_id="op-hist-completed",
        document_id=jd_id,
        document_type="job_description",
        state="completed",
        target_chunk_ids=target_ids,
        obsolete_chunk_ids=[],
    )
    b_store.record_journal_op(
        op_id="op-before",
        document_id=jd_id,
        document_type="job_description",
        state="chroma_upserted",
        target_chunk_ids=target_ids,
        obsolete_chunk_ids=obsolete_ids,
    )
    b_store.record_journal_op(
        op_id="op-rollback",
        document_id=jd_id,
        document_type="job_description",
        state="rollback_pending",
        target_chunk_ids=target_ids,
        obsolete_chunk_ids=obsolete_ids,
    )
    b_store.record_journal_op(
        op_id="op-after",
        document_id=jd_id,
        document_type="job_description",
        state="chroma_upserted",
        target_chunk_ids=target_ids,
        obsolete_chunk_ids=[],
    )

    orig_ops = {
        str(op["op_id"]): op
        for op in b_store.get_journal_ops(document_id=jd_id, document_type="job_description")
    }

    upsert_calls: list[list[str]] = []
    delete_calls: list[str] = []

    class TrackingBM25Store(BM25Store):
        def upsert_chunks(self, chunk_list):
            upsert_calls.append([c.chunk_id for c in chunk_list])
            return super().upsert_chunks(chunk_list)

        def delete_document_chunks(self, document_id: str, document_type=None) -> int:
            delete_calls.append(f"bm25:{document_type}:{document_id}")
            return super().delete_document_chunks(document_id=document_id, document_type=document_type)

    class FailChromaDeleteStore(ChromaVectorStore):
        def delete_document_chunks(self, document_id: str, document_type=None) -> int:
            delete_calls.append(f"chroma_fail:{document_type}:{document_id}")
            raise AppException(message="chroma delete down", status_code=500, code="vector_store_error")

    tracking_b_store = TrackingBM25Store(settings=settings)

    # Pass 1: ChromaDB deletion fails -> BM25 delete is still attempted independently,
    # NO operation changes state, and NO upsert happens from either ordinary op.
    fail_totals = reconcile_indexes(
        document_id=jd_id,
        document_type="job_description",
        settings=settings,
        vector_store=FailChromaDeleteStore(settings=settings),
        bm25_store=tracking_b_store,
    )
    assert fail_totals["incomplete_ops_failed"] == 1
    assert fail_totals["incomplete_ops_resolved"] == 0
    assert fail_totals["superseded_ops_marked"] == 0
    assert fail_totals["bm25_repaired"] == 0
    assert upsert_calls == []
    assert f"chroma_fail:job_description:{jd_id}" in delete_calls
    assert f"bm25:job_description:{jd_id}" in delete_calls

    ops_after_fail = {
        str(op["op_id"]): op
        for op in b_store.get_journal_ops(document_id=jd_id, document_type="job_description")
    }
    assert ops_after_fail["op-hist-completed"]["state"] == "completed"
    assert ops_after_fail["op-before"]["state"] == "chroma_upserted"
    assert ops_after_fail["op-rollback"]["state"] == "rollback_pending"
    assert ops_after_fail["op-after"]["state"] == "chroma_upserted"

    # Pass 2: Both deletions succeed -> op-rollback marked rolled_back with preserved metadata,
    # stale incomplete ops (op-before, op-after) superseded so they cannot replay later,
    # historical completed op preserved, and NO upsert occurs.
    ok_totals = reconcile_indexes(
        document_id=jd_id,
        document_type="job_description",
        settings=settings,
        vector_store=v_store,
        bm25_store=tracking_b_store,
    )
    assert ok_totals["incomplete_ops_resolved"] == 1
    assert ok_totals["incomplete_ops_failed"] == 0
    assert ok_totals["superseded_ops_marked"] == 2
    assert ok_totals["bm25_repaired"] == 0
    assert upsert_calls == []
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    ops_after_ok = {
        str(op["op_id"]): op
        for op in b_store.get_journal_ops(document_id=jd_id, document_type="job_description")
    }
    assert ops_after_ok["op-hist-completed"]["state"] == "completed"
    assert ops_after_ok["op-before"]["state"] == "superseded"
    assert ops_after_ok["op-after"]["state"] == "superseded"
    assert ops_after_ok["op-rollback"]["state"] == "rolled_back"
    assert ops_after_ok["op-rollback"]["seq"] == orig_ops["op-rollback"]["seq"]
    assert ops_after_ok["op-rollback"]["target_chunk_ids_json"] == orig_ops["op-rollback"]["target_chunk_ids_json"]
    assert ops_after_ok["op-rollback"]["obsolete_chunk_ids_json"] == orig_ops["op-rollback"]["obsolete_chunk_ids_json"]
    assert ops_after_ok["op-rollback"]["created_at"] == orig_ops["op-rollback"]["created_at"]

    # Pass 3: Second reconciliation after successful rollback must be a complete no-op:
    # no JD chunks recreated/upserted, no failures, no incomplete ops remaining.
    second_totals = reconcile_indexes(
        document_id=jd_id,
        document_type="job_description",
        settings=settings,
        vector_store=v_store,
        bm25_store=tracking_b_store,
    )
    assert second_totals["incomplete_ops_resolved"] == 0
    assert second_totals["incomplete_ops_failed"] == 0
    assert second_totals["superseded_ops_marked"] == 0
    assert second_totals["bm25_repaired"] == 0
    assert second_totals["bm25_orphans_removed"] == 0
    assert upsert_calls == []
    assert b_store.get_incomplete_journal_ops() == []
    assert v_store.get_chunks(document_type="job_description") == []
    assert b_store.get_existing_chunk_ids(document_type="job_description") == []

    ops_after_second = {
        str(op["op_id"]): op
        for op in b_store.get_journal_ops(document_id=jd_id, document_type="job_description")
    }
    assert ops_after_second["op-hist-completed"]["state"] == "completed"
    assert ops_after_second["op-before"]["state"] == "superseded"
    assert ops_after_second["op-after"]["state"] == "superseded"
    assert ops_after_second["op-rollback"]["state"] == "rolled_back"

    # Existing resume chunks remain intact.
    resumes = hybrid_search_resumes(
        query_text="FastAPI Python",
        top_k=5,
        settings=settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert len(resumes) == 1
    assert resumes[0].resume_id == resume_id
