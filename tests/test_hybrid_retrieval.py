"""Tests for RRF fusion, candidate-level ranking, cross-store sync, and hybrid privacy."""

from pathlib import Path
import threading
import uuid

from fastapi.testclient import TestClient
import pymupdf
import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.main import create_app
from backend.models.pii import PIIAnonymizationResult
from backend.models.rag import (
    BM25SearchResult,
    ChunkMetadata,
    TextChunk,
    VectorSearchResult,
)
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import FakeEmbeddingProvider
from backend.rag.fusion import aggregate_candidates, fuse_results_rrf
from backend.rag import indexing_service
from backend.rag.indexing_service import index_anonymized_resume, reconcile_indexes
from backend.rag.retrieval_service import hybrid_search_resumes
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import save_anonymized_resume


def _settings_for(tmp_path: Path, **overrides: object) -> Settings:
    defaults: dict[str, object] = {
        "_env_file": None,
        "upload_dir": str(tmp_path),
        "chroma_persist_dir": str(tmp_path / "chroma"),
        "chroma_collection_name": "hybrid_test",
        "bm25_persist_dir": str(tmp_path / "bm25"),
        "bm25_db_filename": "hybrid_bm25.sqlite3",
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


def test_rrf_mathematics_single_source_and_duplicate_merging() -> None:
    """RRF computes exact formula, merges duplicates, and keeps single-source hits."""
    r1 = str(uuid.uuid4())
    r2 = str(uuid.uuid4())
    c_both = f"resume:{r1}:0"
    c_sem_only = f"resume:{r2}:0"
    c_bm25_only = f"resume:{r2}:1"

    sem = [
        VectorSearchResult(
            chunk_id=c_both,
            document_id=r1,
            document_type="resume",
            section="skills",
            chunk_index=0,
            text="Python FastAPI",
            distance=0.1,
            score=0.9,
        ),
        # Duplicate chunk_id in semantic list should be ignored after first occurrence
        VectorSearchResult(
            chunk_id=c_both,
            document_id=r1,
            document_type="resume",
            section="skills",
            chunk_index=0,
            text="Python FastAPI",
            distance=0.2,
            score=0.8,
        ),
        VectorSearchResult(
            chunk_id=c_sem_only,
            document_id=r2,
            document_type="resume",
            section="summary",
            chunk_index=0,
            text="Backend developer",
            distance=0.3,
            score=0.7,
        ),
    ]
    bm25 = [
        BM25SearchResult(
            chunk_id=c_bm25_only,
            document_id=r2,
            document_type="resume",
            section="experience",
            chunk_index=1,
            text="gRPC microservices",
            bm25_score=3.5,
        ),
        BM25SearchResult(
            chunk_id=c_both,
            document_id=r1,
            document_type="resume",
            section="skills",
            chunk_index=0,
            text="Python FastAPI",
            bm25_score=2.1,
        ),
    ]

    fused = fuse_results_rrf(sem, bm25, rrf_k=60, semantic_weight=1.0, bm25_weight=1.0)
    by_id = {item.chunk_id: item for item in fused}

    assert len(fused) == 3
    assert by_id[c_both].rrf_score == pytest.approx((1 / 61) + (1 / 62), abs=1e-7)
    assert by_id[c_both].semantic_rank == 1
    assert by_id[c_both].bm25_rank == 2

    assert by_id[c_sem_only].rrf_score == pytest.approx(1 / 63, abs=1e-7)
    assert by_id[c_sem_only].bm25_rank is None

    assert by_id[c_bm25_only].rrf_score == pytest.approx(1 / 61, abs=1e-7)
    assert by_id[c_bm25_only].semantic_rank is None


def test_candidate_aggregation_corroboration_and_crowding() -> None:
    """Groups by resume_id, caps evidence at 3, and rewards distinct-section corroboration."""
    r_diverse = str(uuid.uuid4())
    r_single_section = str(uuid.uuid4())

    # r_diverse has strong matches in skills + experience + projects
    # r_single_section has 5 chunks all in 'experience'
    fused = [
        # r_diverse
        fuse_results_rrf(
            [
                VectorSearchResult(
                    chunk_id=f"resume:{r_diverse}:0",
                    document_id=r_diverse,
                    document_type="resume",
                    section="skills",
                    chunk_index=0,
                    text="Python FastAPI",
                    distance=0.1,
                    score=0.9,
                ),
                VectorSearchResult(
                    chunk_id=f"resume:{r_diverse}:1",
                    document_id=r_diverse,
                    document_type="resume",
                    section="experience",
                    chunk_index=1,
                    text="Built APIs",
                    distance=0.2,
                    score=0.8,
                ),
            ],
            [],
            rrf_k=60,
        )[0],
        fuse_results_rrf(
            [],
            [
                BM25SearchResult(
                    chunk_id=f"resume:{r_diverse}:1",
                    document_id=r_diverse,
                    document_type="resume",
                    section="experience",
                    chunk_index=1,
                    text="Built APIs",
                    bm25_score=3.0,
                )
            ],
            rrf_k=60,
        )[0],
    ]
    # Add 5 chunks for r_single_section so we verify crowding & max_evidence=3
    for i in range(5):
        fused.extend(
            fuse_results_rrf(
                [],
                [
                    BM25SearchResult(
                        chunk_id=f"resume:{r_single_section}:{i}",
                        document_id=r_single_section,
                        document_type="resume",
                        section="experience",
                        chunk_index=i,
                        text=f"Chunk {i}",
                        bm25_score=1.0,
                    )
                ],
                rrf_k=60,
            )
        )

    candidates = aggregate_candidates(fused, top_k=5, max_evidence=3)
    assert len(candidates) == 2
    by_resume = {c.resume_id: c for c in candidates}

    assert len(by_resume[r_single_section].evidence) == 3
    assert by_resume[r_single_section].matched_chunk_count == 5

    # Distinct-section corroboration check: evidence includes both 'skills' and 'experience'
    diverse_sections = {e.section for e in by_resume[r_diverse].evidence}
    assert {"skills", "experience"} <= diverse_sections
    expected_score = round(
        by_resume[r_diverse].evidence[0].rrf_score
        + 0.25 * by_resume[r_diverse].evidence[1].rrf_score,
        8,
    )
    assert by_resume[r_diverse].hybrid_score == expected_score


def test_cross_store_reindex_cleanup_and_reconciliation(tmp_path: Path) -> None:
    """Re-indexing cleans stale chunks in both stores; reconcile_indexes repairs drift."""
    settings = _settings_for(tmp_path, chunk_size_chars=120, chunk_overlap_chars=20)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    long_artifact = PIIAnonymizationResult(
        anonymized_text="Skills:\nPython FastAPI\n\nExperience:\n"
        + ("Designed distributed microservices. " * 6),
        detected_entity_types=[],
        detection_count=0,
        original_character_count=250,
        anonymized_character_count=250,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, long_artifact, settings=settings)
    first = index_anonymized_resume(
        resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert first.chunks_indexed >= 3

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
        resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert second.chunks_indexed == 1
    assert v_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]
    assert b_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]

    # Simulate partial cross-store drift: orphan in BM25 + missing in BM25
    orphan = TextChunk(
        chunk_id=f"resume:{resume_id}:99",
        text="Orphan chunk",
        metadata=ChunkMetadata(
            document_id=resume_id,
            document_type="resume",
            section="experience",
            chunk_index=99,
        ),
    )
    b_store.upsert_chunks([orphan])
    b_store.delete_chunk_ids([f"resume:{resume_id}:0"])

    report = reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert report["bm25_repaired"] == 1
    assert report["bm25_orphans_removed"] == 1
    assert b_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]


def test_embedding_failure_leaves_chroma_and_bm25_untouched(tmp_path: Path) -> None:
    """Embedding failure aborts before mutating ChromaDB or BM25Store."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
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
        resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )

    class _FailingEmbedder(FakeEmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            raise AppException("Provider down", status_code=502, code="embedding_provider_error")

    with pytest.raises(AppException) as exc_info:
        index_anonymized_resume(
            resume_id,
            settings=settings,
            embedding_provider=_FailingEmbedder(dimensions=64),
            vector_store=v_store,
            bm25_store=b_store,
        )

    assert exc_info.value.status_code == 502
    assert v_store.count() == 1
    assert b_store.count() == 1


def test_hybrid_search_resumes_end_to_end_privacy_and_logs(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    """End-to-end hybrid search returns ranked candidates with no raw PII in evidence or logs."""
    settings = _settings_for(tmp_path)
    client = TestClient(create_app(app_settings=settings))

    raw_pii = (
        "Rohan Verma",
        "rohan.verma@example.com",
        "98765-43210",
        "Bengaluru",
        "Acme FinTech Systems",
    )
    pdf_bytes = _make_pdf_bytes(
        "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 98765-43210\n"
        "Location: Bengaluru\n\n"
        "Skills:\nPython, FastAPI, PostgreSQL, gRPC\n\n"
        "Experience:\nSenior Engineer worked at Acme FinTech Systems\n"
        "Built gRPC microservices with FastAPI."
    )
    res = client.post(
        "/api/v1/resumes/upload",
        files={"file": ("synthetic.pdf", pdf_bytes, "application/pdf")},
    )
    assert res.status_code == 201
    resume_id = res.json()["resume_id"]

    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)

    index_anonymized_resume(
        resume_id=resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )

    candidates = hybrid_search_resumes(
        query_text="Python FastAPI gRPC PostgreSQL",
        top_k=5,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )

    assert len(candidates) == 1
    candidate = candidates[0]
    assert candidate.resume_id == resume_id
    assert set(candidate.retrieval_sources) == {"semantic", "bm25"}
    assert "Retrieved through semantic search." in candidate.ranking_reasons
    assert "Retrieved through BM25." in candidate.ranking_reasons
    assert any("evidence chunk(s) selected" in r for r in candidate.ranking_reasons)
    evidence_text = "\n".join(e.text for e in candidate.evidence)
    assert "FastAPI" in evidence_text

    logs = capsys.readouterr().out
    for secret in raw_pii:
        assert secret not in evidence_text
        assert secret not in logs


@pytest.mark.parametrize("failing_store", ["chroma", "bm25"])
def test_obsolete_deletion_failure_preserves_journal_and_reconciles(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failing_store: str,
) -> None:
    """ChromaDB or BM25 obsolete deletion failure records incomplete journal and recovers."""
    settings = _settings_for(tmp_path, chunk_size_chars=120, chunk_overlap_chars=20)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    long_artifact = PIIAnonymizationResult(
        anonymized_text="Skills:\nPython FastAPI\n\nExperience:\n"
        + ("Designed distributed microservices. " * 6),
        detected_entity_types=[],
        detection_count=0,
        original_character_count=250,
        anonymized_character_count=250,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, long_artifact, settings=settings)
    first = index_anonymized_resume(
        resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert first.chunks_indexed >= 3

    short_artifact = PIIAnonymizationResult(
        anonymized_text="Skills:\nPython FastAPI",
        detected_entity_types=[],
        detection_count=0,
        original_character_count=22,
        anonymized_character_count=22,
        status="no_pii_detected",
    )
    save_anonymized_resume(resume_id, short_artifact, settings=settings)

    target_obj = v_store if failing_store == "chroma" else b_store
    with monkeypatch.context() as mp:
        def fail_delete(chunk_ids: list[str]) -> int:
            raise OSError("Simulated obsolete cleanup failure")

        mp.setattr(target_obj, "delete_chunk_ids", fail_delete)

        with pytest.raises(AppException) as exc_info:
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )

    assert exc_info.value.status_code == 500
    assert exc_info.value.code == "obsolete_cleanup_error"
    incomplete = b_store.get_incomplete_journal_ops()
    assert len(incomplete) == 1
    assert incomplete[0]["state"] == "failed_cleanup"

    # Reconcile repairs obsolete chunks in both stores and marks completed
    summary = reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert summary["incomplete_ops_resolved"] == 1
    assert summary["incomplete_ops_failed"] == 0
    assert summary["obsolete_chunks_cleaned"] >= 1
    assert b_store.get_incomplete_journal_ops() == []
    assert v_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]
    assert b_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]

    # Repeated reconciliation is idempotent
    second_summary = reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert second_summary == {
        "bm25_repaired": 0,
        "bm25_orphans_removed": 0,
        "obsolete_chunks_cleaned": 0,
        "incomplete_ops_resolved": 0,
        "superseded_ops_marked": 0,
        "incomplete_ops_failed": 0,
    }


def test_interrupted_after_upserts_before_obsolete_delete_and_failed_reconcile(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Simulated interruption at bm25_upserted repairs on reconcile; failed reconcile keeps journal."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    chunks = [
        TextChunk(
            chunk_id=f"resume:{resume_id}:0",
            text="Python FastAPI",
            metadata=ChunkMetadata(
                document_id=resume_id,
                document_type="resume",
                section="skills",
                chunk_index=0,
            ),
        ),
        TextChunk(
            chunk_id=f"resume:{resume_id}:1",
            text="Old obsolete chunk",
            metadata=ChunkMetadata(
                document_id=resume_id,
                document_type="resume",
                section="experience",
                chunk_index=1,
            ),
        ),
    ]
    v_store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    b_store.upsert_chunks(chunks)

    # Simulate interruption right after both stores upserted chunk 0, before deleting chunk 1
    b_store.record_journal_op(
        op_id="interrupted-op-1",
        document_id=resume_id,
        document_type="resume",
        state="bm25_upserted",
        target_chunk_ids=[f"resume:{resume_id}:0"],
        obsolete_chunk_ids=[f"resume:{resume_id}:1"],
    )

    # First, simulate a failure during reconcile -> journal record must stay incomplete
    with monkeypatch.context() as mp:
        def failing_delete(chunk_ids: list[str]) -> int:
            raise RuntimeError("Transient store error")

        mp.setattr(v_store, "delete_chunk_ids", failing_delete)
        failed_summary = reconcile_indexes(
            document_id=resume_id,
            document_type="resume",
            settings=settings,
            vector_store=v_store,
            bm25_store=b_store,
        )

    assert failed_summary["incomplete_ops_failed"] == 1
    assert failed_summary["incomplete_ops_resolved"] == 0
    assert len(b_store.get_incomplete_journal_ops()) == 1

    # Now reconcile succeeds and cleans obsolete chunk 1 from both stores
    repaired_summary = reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert repaired_summary["incomplete_ops_resolved"] == 1
    assert repaired_summary["obsolete_chunks_cleaned"] == 2
    assert b_store.get_incomplete_journal_ops() == []
    assert v_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]
    assert b_store.get_existing_chunk_ids(resume_id, "resume") == [f"resume:{resume_id}:0"]


def test_superseded_older_op_never_deletes_newer_completed_chunks(
    tmp_path: Path,
) -> None:
    """Op A (incomplete) with obsolete=[c1, c2] followed by Op B (completed) with target=[c0, c1] keeps c1."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    c0 = TextChunk(
        chunk_id=f"resume:{resume_id}:0",
        text="Version 2 chunk 0",
        metadata=ChunkMetadata(
            document_id=resume_id, document_type="resume", section="skills", chunk_index=0
        ),
    )
    c1 = TextChunk(
        chunk_id=f"resume:{resume_id}:1",
        text="Version 2 chunk 1",
        metadata=ChunkMetadata(
            document_id=resume_id, document_type="resume", section="experience", chunk_index=1
        ),
    )
    v_store.upsert_chunks([c0, c1], embedder.embed_documents([c0.text, c1.text]))
    b_store.upsert_chunks([c0, c1])

    # Older Operation A failed cleanup with overlapping obsolete c1
    b_store.record_journal_op(
        op_id="op-a-older",
        document_id=resume_id,
        document_type="resume",
        state="failed_cleanup",
        target_chunk_ids=[c0.chunk_id],
        obsolete_chunk_ids=[c1.chunk_id, f"resume:{resume_id}:2"],
    )
    # Newer Operation B completed with target [c0, c1]
    b_store.record_journal_op(
        op_id="op-b-newer",
        document_id=resume_id,
        document_type="resume",
        state="completed",
        target_chunk_ids=[c0.chunk_id, c1.chunk_id],
        obsolete_chunk_ids=[f"resume:{resume_id}:2"],
    )

    summary = reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert summary["superseded_ops_marked"] == 1
    assert summary["obsolete_chunks_cleaned"] == 0
    assert set(v_store.get_existing_chunk_ids(resume_id, "resume")) == {
        c0.chunk_id,
        c1.chunk_id,
    }
    assert set(b_store.get_existing_chunk_ids(resume_id, "resume")) == {
        c0.chunk_id,
        c1.chunk_id,
    }
    assert b_store.get_incomplete_journal_ops() == []

    # Idempotent on repeat
    repeat = reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )
    assert repeat == {
        "bm25_repaired": 0,
        "bm25_orphans_removed": 0,
        "obsolete_chunks_cleaned": 0,
        "incomplete_ops_resolved": 0,
        "superseded_ops_marked": 0,
        "incomplete_ops_failed": 0,
    }


def test_multiple_incomplete_ops_protect_newer_pending_before_chroma(
    tmp_path: Path,
) -> None:
    """Older incomplete op cannot delete chunk IDs targeted by a newer pending_chroma op."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    chunks = [
        TextChunk(
            chunk_id=f"resume:{resume_id}:{i}",
            text=f"Chunk {i}",
            metadata=ChunkMetadata(
                document_id=resume_id,
                document_type="resume",
                section="skills",
                chunk_index=i,
            ),
        )
        for i in range(3)
    ]
    v_store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))
    b_store.upsert_chunks(chunks)

    # Op A wants to delete chunk 1 and chunk 2
    b_store.record_journal_op(
        op_id="op-a-incomplete",
        document_id=resume_id,
        document_type="resume",
        state="failed_cleanup",
        target_chunk_ids=[f"resume:{resume_id}:0"],
        obsolete_chunk_ids=[f"resume:{resume_id}:1", f"resume:{resume_id}:2"],
    )
    # Op B is pending before ChromaDB upsert and targets chunk 0 and chunk 1
    b_store.record_journal_op(
        op_id="op-b-pending",
        document_id=resume_id,
        document_type="resume",
        state="pending_chroma",
        target_chunk_ids=[f"resume:{resume_id}:0", f"resume:{resume_id}:1"],
        obsolete_chunk_ids=[f"resume:{resume_id}:2"],
    )

    reconcile_indexes(
        document_id=resume_id,
        document_type="resume",
        settings=settings,
        vector_store=v_store,
        bm25_store=b_store,
    )

    # Chunk 1 must NOT be deleted because Op B targets it; chunk 2 may be cleaned
    assert f"resume:{resume_id}:1" in v_store.get_existing_chunk_ids(resume_id, "resume")
    assert f"resume:{resume_id}:1" in b_store.get_existing_chunk_ids(resume_id, "resume")
    assert f"resume:{resume_id}:2" not in v_store.get_existing_chunk_ids(resume_id, "resume")
    # Unresolved ops are preserved, not silently discarded
    assert len(b_store.get_incomplete_journal_ops()) == 2


def test_different_documents_journal_ops_do_not_interfere(tmp_path: Path) -> None:
    """Reconciling one document's incomplete op does not alter another document's chunks."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    doc_1 = str(uuid.uuid4())
    doc_2 = str(uuid.uuid4())

    c_doc1 = TextChunk(
        chunk_id=f"resume:{doc_1}:0",
        text="Doc 1 Python",
        metadata=ChunkMetadata(
            document_id=doc_1, document_type="resume", section="skills", chunk_index=0
        ),
    )
    c_doc2_0 = TextChunk(
        chunk_id=f"resume:{doc_2}:0",
        text="Doc 2 FastAPI",
        metadata=ChunkMetadata(
            document_id=doc_2, document_type="resume", section="skills", chunk_index=0
        ),
    )
    c_doc2_1 = TextChunk(
        chunk_id=f"resume:{doc_2}:1",
        text="Doc 2 Obsolete",
        metadata=ChunkMetadata(
            document_id=doc_2, document_type="resume", section="experience", chunk_index=1
        ),
    )
    all_chunks = [c_doc1, c_doc2_0, c_doc2_1]
    v_store.upsert_chunks(all_chunks, embedder.embed_documents([c.text for c in all_chunks]))
    b_store.upsert_chunks(all_chunks)

    b_store.record_journal_op(
        op_id="op-doc1",
        document_id=doc_1,
        document_type="resume",
        state="completed",
        target_chunk_ids=[c_doc1.chunk_id],
        obsolete_chunk_ids=[],
    )
    b_store.record_journal_op(
        op_id="op-doc2",
        document_id=doc_2,
        document_type="resume",
        state="failed_cleanup",
        target_chunk_ids=[c_doc2_0.chunk_id],
        obsolete_chunk_ids=[c_doc2_1.chunk_id],
    )

    reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)

    assert v_store.get_existing_chunk_ids(doc_1, "resume") == [c_doc1.chunk_id]
    assert b_store.get_existing_chunk_ids(doc_1, "resume") == [c_doc1.chunk_id]
    assert v_store.get_existing_chunk_ids(doc_2, "resume") == [c_doc2_0.chunk_id]
    assert b_store.get_existing_chunk_ids(doc_2, "resume") == [c_doc2_0.chunk_id]


def test_same_document_concurrent_indexing_is_serialized(tmp_path: Path) -> None:
    """Simultaneous indexing for the same document serializes and never mixes versions."""
    settings = _settings_for(tmp_path, chunk_size_chars=120, chunk_overlap_chars=20)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    first_started = threading.Event()
    release_first = threading.Event()
    state_lock = threading.Lock()
    active_count = 0
    max_active = 0

    class _CoordinatedEmbedder(FakeEmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            nonlocal active_count, max_active
            with state_lock:
                active_count += 1
                max_active = max(max_active, active_count)
                is_first = not first_started.is_set()
                if is_first:
                    first_started.set()
            try:
                if is_first:
                    assert release_first.wait(timeout=5.0)
                return super().embed_documents(texts)
            finally:
                with state_lock:
                    active_count -= 1

    embedder = _CoordinatedEmbedder(dimensions=64)
    version_a = (
        "Skills:\nPython FastAPI\n\nExperience:\n"
        + ("Version A distributed microservices. " * 6)
    )
    version_b = "Skills:\nGo Kubernetes"

    save_anonymized_resume(
        resume_id,
        PIIAnonymizationResult(
            anonymized_text=version_a,
            detected_entity_types=[],
            detection_count=0,
            original_character_count=len(version_a),
            anonymized_character_count=len(version_a),
            status="no_pii_detected",
        ),
        settings=settings,
    )

    errors: list[BaseException] = []

    def run_index_a() -> None:
        try:
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )
        except BaseException as exc:
            errors.append(exc)

    def run_index_b() -> None:
        try:
            assert first_started.wait(timeout=5.0)
            save_anonymized_resume(
                resume_id,
                PIIAnonymizationResult(
                    anonymized_text=version_b,
                    detected_entity_types=[],
                    detection_count=0,
                    original_character_count=len(version_b),
                    anonymized_character_count=len(version_b),
                    status="no_pii_detected",
                ),
                settings=settings,
            )
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=run_index_a)
    t2 = threading.Thread(target=run_index_b)
    t1.start()
    t2.start()
    assert first_started.wait(timeout=5.0)
    release_first.set()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []
    assert max_active == 1

    chroma_chunks = v_store.get_chunks(document_id=resume_id, document_type="resume")
    bm25_ids = set(b_store.get_existing_chunk_ids(resume_id, "resume"))
    chroma_ids = {c.chunk_id for c in chroma_chunks}
    assert chroma_ids == bm25_ids
    # Final index is one complete version (version B: 1 chunk), never a mixture
    assert chroma_ids == {f"resume:{resume_id}:0"}
    assert "Go Kubernetes" in chroma_chunks[0].text
    assert "Version A" not in chroma_chunks[0].text


def test_different_documents_index_concurrently(tmp_path: Path) -> None:
    """Two different documents can index concurrently without blocking each other."""
    settings = _settings_for(tmp_path)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    doc_1 = str(uuid.uuid4())
    doc_2 = str(uuid.uuid4())

    for did, text in ((doc_1, "Skills:\nPython"), (doc_2, "Skills:\nRust")):
        save_anonymized_resume(
            did,
            PIIAnonymizationResult(
                anonymized_text=text,
                detected_entity_types=[],
                detection_count=0,
                original_character_count=len(text),
                anonymized_character_count=len(text),
                status="no_pii_detected",
            ),
            settings=settings,
        )

    barrier = threading.Barrier(2, timeout=5.0)

    class _BarrierEmbedder(FakeEmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            barrier.wait()
            return super().embed_documents(texts)

    embedder = _BarrierEmbedder(dimensions=64)
    errors: list[BaseException] = []

    def index_one(did: str) -> None:
        try:
            index_anonymized_resume(
                did,
                settings=settings,
                embedding_provider=embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )
        except BaseException as exc:
            errors.append(exc)

    t1 = threading.Thread(target=index_one, args=(doc_1,))
    t2 = threading.Thread(target=index_one, args=(doc_2,))
    t1.start()
    t2.start()
    t1.join(timeout=10.0)
    t2.join(timeout=10.0)

    assert errors == []
    assert v_store.get_existing_chunk_ids(doc_1, "resume") == [f"resume:{doc_1}:0"]
    assert v_store.get_existing_chunk_ids(doc_2, "resume") == [f"resume:{doc_2}:0"]


@pytest.mark.parametrize(
    "failure_stage",
    ["embed", "chroma_upsert", "bm25_upsert", "obsolete_delete"],
)
def test_document_lock_released_on_all_failure_stages(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    failure_stage: str,
) -> None:
    """Per-document lock is always released even if any indexing stage fails."""
    settings = _settings_for(tmp_path, chunk_size_chars=120, chunk_overlap_chars=20)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    # Seed initial 3-chunk version so obsolete_delete has chunks to delete
    long_text = "Skills:\nPython\n\nExperience:\n" + ("Distributed APIs. " * 10)
    save_anonymized_resume(
        resume_id,
        PIIAnonymizationResult(
            anonymized_text=long_text,
            detected_entity_types=[],
            detection_count=0,
            original_character_count=len(long_text),
            anonymized_character_count=len(long_text),
            status="no_pii_detected",
        ),
        settings=settings,
    )
    index_anonymized_resume(
        resume_id,
        settings=settings,
        embedding_provider=embedder,
        vector_store=v_store,
        bm25_store=b_store,
    )

    short_text = "Skills:\nPython FastAPI"
    save_anonymized_resume(
        resume_id,
        PIIAnonymizationResult(
            anonymized_text=short_text,
            detected_entity_types=[],
            detection_count=0,
            original_character_count=len(short_text),
            anonymized_character_count=len(short_text),
            status="no_pii_detected",
        ),
        settings=settings,
    )

    active_embedder: FakeEmbeddingProvider = embedder
    if failure_stage == "embed":
        class _FailEmbed(FakeEmbeddingProvider):
            def embed_documents(self, texts: list[str]) -> list[list[float]]:
                raise AppException("Embed fail", status_code=502, code="embedding_provider_error")

        active_embedder = _FailEmbed(dimensions=64)

    with monkeypatch.context() as mp:
        if failure_stage == "chroma_upsert":
            mp.setattr(v_store, "upsert_chunks", lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("Chroma fail")))
        elif failure_stage == "bm25_upsert":
            mp.setattr(b_store, "upsert_chunks", lambda *a, **kw: (_ for _ in ()).throw(OSError("BM25 fail")))
        elif failure_stage == "obsolete_delete":
            mp.setattr(v_store, "delete_chunk_ids", lambda *a, **kw: (_ for _ in ()).throw(OSError("Delete fail")))

        with pytest.raises(AppException):
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=active_embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )

    # Lock must be released: another thread can immediately index the same document
    done = threading.Event()
    retry_errors: list[BaseException] = []

    def retry_index() -> None:
        try:
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )
            done.set()
        except BaseException as exc:
            retry_errors.append(exc)

    t = threading.Thread(target=retry_index)
    t.start()
    assert done.wait(timeout=5.0)
    t.join(timeout=5.0)
    assert not t.is_alive()
    assert retry_errors == []
    assert done.is_set()
    assert indexing_service._DOC_LOCKS == {}


def test_ordinary_drift_repair_preserves_targets_of_unresolved_ops_and_missing_targets(
    tmp_path: Path,
) -> None:
    """Drift repair keeps unresolved target IDs; missing Chroma vs BM25 targets behave safely."""
    settings = _settings_for(tmp_path)
    embedder = FakeEmbeddingProvider(dimensions=64)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)

    doc_pending = str(uuid.uuid4())
    doc_chroma_up = str(uuid.uuid4())

    # 1. doc_pending has a chunk in BM25 protected by pending_chroma (missing in Chroma)
    c_pending = TextChunk(
        chunk_id=f"resume:{doc_pending}:0",
        text="Protected pending target",
        metadata=ChunkMetadata(
            document_id=doc_pending, document_type="resume", section="skills", chunk_index=0
        ),
    )
    b_store.upsert_chunks([c_pending])
    b_store.record_journal_op(
        op_id="op-pending-1",
        document_id=doc_pending,
        document_type="resume",
        state="pending_chroma",
        target_chunk_ids=[c_pending.chunk_id],
        obsolete_chunk_ids=[],
    )

    # 2. doc_chroma_up has chunk in ChromaDB (chroma_upserted) missing in BM25
    c_up = TextChunk(
        chunk_id=f"resume:{doc_chroma_up}:0",
        text="Repaired from Chroma",
        metadata=ChunkMetadata(
            document_id=doc_chroma_up, document_type="resume", section="skills", chunk_index=0
        ),
    )
    v_store.upsert_chunks([c_up], embedder.embed_documents([c_up.text]))
    b_store.record_journal_op(
        op_id="op-chroma-up-1",
        document_id=doc_chroma_up,
        document_type="resume",
        state="chroma_upserted",
        target_chunk_ids=[c_up.chunk_id],
        obsolete_chunk_ids=[],
    )

    summary = reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)
    assert summary["incomplete_ops_resolved"] == 1
    assert summary["incomplete_ops_failed"] == 1
    assert summary["bm25_repaired"] == 1
    assert summary["bm25_orphans_removed"] == 0
    # Protected pending target was NOT deleted by ordinary drift repair
    assert b_store.get_existing_chunk_ids(doc_pending, "resume") == [c_pending.chunk_id]
    # Missing BM25 target was repaired from ChromaDB
    assert b_store.get_existing_chunk_ids(doc_chroma_up, "resume") == [c_up.chunk_id]

    # Repeated reconciliation is idempotent
    repeat = reconcile_indexes(settings=settings, vector_store=v_store, bm25_store=b_store)
    assert repeat["incomplete_ops_resolved"] == 0
    assert repeat["bm25_repaired"] == 0
    assert repeat["bm25_orphans_removed"] == 0
    assert b_store.get_existing_chunk_ids(doc_pending, "resume") == [c_pending.chunk_id]


def test_single_worker_reconcile_blocked_while_indexing_holds_document_lock(
    tmp_path: Path,
) -> None:
    """Single-worker thread safety: reconcile_indexes cannot mutate a document while indexing holds its lock."""
    settings = _settings_for(tmp_path)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    save_anonymized_resume(
        resume_id,
        PIIAnonymizationResult(
            anonymized_text="Skills:\nPython FastAPI",
            detected_entity_types=[],
            detection_count=0,
            original_character_count=22,
            anonymized_character_count=22,
            status="no_pii_detected",
        ),
        settings=settings,
    )

    in_lock = threading.Event()
    release_indexing = threading.Event()
    reconcile_started = threading.Event()
    reconcile_finished = threading.Event()
    errors: list[BaseException] = []

    class _BlockingEmbedder(FakeEmbeddingProvider):
        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            in_lock.set()
            assert release_indexing.wait(timeout=5.0)
            return super().embed_documents(texts)

    def run_index() -> None:
        try:
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=_BlockingEmbedder(dimensions=64),
                vector_store=v_store,
                bm25_store=b_store,
            )
        except BaseException as exc:
            errors.append(exc)

    def run_reconcile() -> None:
        try:
            reconcile_started.set()
            reconcile_indexes(
                document_id=resume_id,
                document_type="resume",
                settings=settings,
                vector_store=v_store,
                bm25_store=b_store,
            )
            reconcile_finished.set()
        except BaseException as exc:
            errors.append(exc)

    t_idx = threading.Thread(target=run_index)
    t_idx.start()
    assert in_lock.wait(timeout=5.0)

    t_rec = threading.Thread(target=run_reconcile)
    t_rec.start()
    assert reconcile_started.wait(timeout=5.0)
    # Reconcile must remain blocked while indexing holds the document lock
    assert not reconcile_finished.wait(timeout=0.1)

    release_indexing.set()
    t_idx.join(timeout=10.0)
    t_rec.join(timeout=10.0)

    assert not t_idx.is_alive() and not t_rec.is_alive()
    assert errors == []
    assert reconcile_finished.is_set()
    assert indexing_service._DOC_LOCKS == {}


def test_single_worker_resume_artifact_loaded_after_lock_prevents_stale_overwrite(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Single-worker thread safety: waiting indexer loads latest artifact after acquiring lock."""
    settings = _settings_for(tmp_path)
    v_store = ChromaVectorStore(settings=settings)
    b_store = BM25Store(settings=settings)
    resume_id = str(uuid.uuid4())

    v1_text = "Skills:\nLegacy Python Flask"
    v2_text = "Skills:\nModern Python FastAPI PostgreSQL"

    save_anonymized_resume(
        resume_id,
        PIIAnonymizationResult(
            anonymized_text=v1_text,
            detected_entity_types=[],
            detection_count=0,
            original_character_count=len(v1_text),
            anonymized_character_count=len(v1_text),
            status="no_pii_detected",
        ),
        settings=settings,
    )

    first_locked = threading.Event()
    release_first = threading.Event()
    load_order: list[str] = []
    orig_get = indexing_service.get_anonymized_resume

    def tracking_get(resume_id: str, settings: Settings) -> PIIAnonymizationResult:
        res = orig_get(resume_id=resume_id, settings=settings)
        load_order.append(res.anonymized_text)
        return res

    class _FirstBlockingEmbedder(FakeEmbeddingProvider):
        def __init__(self) -> None:
            super().__init__(dimensions=64)
            self._calls = 0

        def embed_documents(self, texts: list[str]) -> list[list[float]]:
            self._calls += 1
            if self._calls == 1:
                first_locked.set()
                assert release_first.wait(timeout=5.0)
            return super().embed_documents(texts)

    embedder = _FirstBlockingEmbedder()
    errors: list[BaseException] = []

    def run_req(tag: str) -> None:
        try:
            index_anonymized_resume(
                resume_id,
                settings=settings,
                embedding_provider=embedder,
                vector_store=v_store,
                bm25_store=b_store,
            )
        except BaseException as exc:
            errors.append(exc)

    with monkeypatch.context() as mp:
        mp.setattr(indexing_service, "get_anonymized_resume", tracking_get)

        t1 = threading.Thread(target=run_req, args=("req1",))
        t1.start()
        assert first_locked.wait(timeout=5.0)

        # While t1 holds the lock, a newer artifact v2 is saved and t2 waits on the lock
        save_anonymized_resume(
            resume_id,
            PIIAnonymizationResult(
                anonymized_text=v2_text,
                detected_entity_types=[],
                detection_count=0,
                original_character_count=len(v2_text),
                anonymized_character_count=len(v2_text),
                status="no_pii_detected",
            ),
            settings=settings,
        )
        t2 = threading.Thread(target=run_req, args=("req2",))
        t2.start()

        # Verify t2 has NOT called get_anonymized_resume yet while t1 holds the lock
        assert len(load_order) == 1

        release_first.set()
        t1.join(timeout=10.0)
        t2.join(timeout=10.0)

    assert not t1.is_alive() and not t2.is_alive()
    assert errors == []
    assert load_order == [v1_text, v2_text]

    final_chunks = v_store.get_chunks(document_id=resume_id, document_type="resume")
    assert len(final_chunks) == 1
    assert "Modern Python FastAPI PostgreSQL" in final_chunks[0].text
    assert "Legacy Python Flask" not in final_chunks[0].text
    assert indexing_service._DOC_LOCKS == {}


def test_document_lock_cleans_up_registry_if_acquire_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """If lock.acquire() raises before acquiring, ref_count decrements and entry is removed."""

    class _FailingAcquireLock:
        def acquire(self) -> bool:
            raise RuntimeError("Simulated lock acquire interruption")

        def release(self) -> None:
            raise AssertionError("release() must not be called when acquire() failed")

    doc_id = str(uuid.uuid4())
    with monkeypatch.context() as mp:
        mp.setattr(indexing_service.threading, "Lock", _FailingAcquireLock)
        with pytest.raises(RuntimeError, match="Simulated lock acquire interruption"):
            with indexing_service._document_lock("resume", doc_id):
                pass

    assert indexing_service._DOC_LOCKS == {}
