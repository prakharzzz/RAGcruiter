"""Tests for persistent ChromaDB vector store with explicit embeddings."""

from pathlib import Path
import uuid

import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.models.rag import ChunkMetadata, TextChunk
from backend.rag.embeddings import FakeEmbeddingProvider
from backend.rag.vector_store import ChromaVectorStore


def _store_for(tmp_path: Path, dimensions: int = 32) -> ChromaVectorStore:
    """Create an isolated ChromaVectorStore in tmp_path."""
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        chroma_persist_dir=str(tmp_path / "chroma"),
        chroma_collection_name="test_documents",
        embedding_dimensions=dimensions,
    )
    return ChromaVectorStore(settings=settings)


def _chunk(doc_id: str, doc_type: str, section: str, idx: int, text: str) -> TextChunk:
    return TextChunk(
        chunk_id=f"{doc_type}:{doc_id}:{idx}",
        text=text,
        metadata=ChunkMetadata(
            document_id=doc_id,
            document_type=doc_type,  # type: ignore[arg-type]
            section=section,
            chunk_index=idx,
        ),
    )


def test_upsert_idempotency_and_persistence(tmp_path: Path) -> None:
    """Upserting the same chunk IDs updates in place without duplicating."""
    store = _store_for(tmp_path, dimensions=32)
    embedder = FakeEmbeddingProvider(dimensions=32)
    doc_id = str(uuid.uuid4())

    chunks = [
        _chunk(doc_id, "resume", "skills", 0, "Python FastAPI"),
        _chunk(doc_id, "resume", "experience", 1, "Built REST APIs"),
    ]
    vectors = embedder.embed_documents([c.text for c in chunks])
    store.upsert_chunks(chunks, vectors)
    assert store.count() == 2

    # Re-upsert same IDs with updated text
    updated = [
        _chunk(doc_id, "resume", "skills", 0, "Python FastAPI PostgreSQL"),
        _chunk(doc_id, "resume", "experience", 1, "Built microservices"),
    ]
    store.upsert_chunks(updated, embedder.embed_documents([c.text for c in updated]))
    assert store.count() == 2

    # Re-open PersistentClient from disk
    reopened = _store_for(tmp_path, dimensions=32)
    assert reopened.count() == 2
    assert set(reopened.get_existing_chunk_ids(doc_id, "resume")) == {
        f"resume:{doc_id}:0",
        f"resume:{doc_id}:1",
    }


def test_metadata_filtering_and_similarity_ordering(tmp_path: Path) -> None:
    """Query filters by document_type/section and ranks matching content first."""
    store = _store_for(tmp_path, dimensions=64)
    embedder = FakeEmbeddingProvider(dimensions=64)
    resume_id = str(uuid.uuid4())
    jd_id = str(uuid.uuid4())

    chunks = [
        _chunk(resume_id, "resume", "skills", 0, "Python FastAPI PostgreSQL Docker"),
        _chunk(resume_id, "resume", "education", 1, "Bachelor of Technology"),
        _chunk(jd_id, "job_description", "requirements", 0, "Python FastAPI PostgreSQL"),
    ]
    store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    query_vec = embedder.embed_query("Python FastAPI PostgreSQL")
    resume_hits = store.query(query_vec, top_k=5, document_type="resume")
    assert len(resume_hits) == 2
    assert all(hit.document_type == "resume" for hit in resume_hits)
    assert resume_hits[0].section == "skills"
    assert resume_hits[0].score >= resume_hits[1].score

    skills_only = store.query(
        query_vec, top_k=5, document_type="resume", section="skills"
    )
    assert len(skills_only) == 1
    assert skills_only[0].document_id == resume_id


def test_delete_obsolete_and_document_chunks(tmp_path: Path) -> None:
    """Supports deleting specific obsolete chunk IDs and all chunks for a document."""
    store = _store_for(tmp_path, dimensions=16)
    embedder = FakeEmbeddingProvider(dimensions=16)
    doc_a = str(uuid.uuid4())
    doc_b = str(uuid.uuid4())

    chunks = [
        _chunk(doc_a, "resume", "skills", 0, "Python"),
        _chunk(doc_a, "resume", "experience", 1, "FastAPI"),
        _chunk(doc_b, "resume", "skills", 0, "Java"),
    ]
    store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    deleted = store.delete_chunk_ids([f"resume:{doc_a}:1"])
    assert deleted == 1
    assert store.get_existing_chunk_ids(doc_a, "resume") == [f"resume:{doc_a}:0"]

    removed_doc_a = store.delete_document_chunks(doc_a, "resume")
    assert removed_doc_a == 1
    assert store.count() == 1
    assert store.get_existing_chunk_ids(doc_b, "resume") == [f"resume:{doc_b}:0"]


def test_dimension_mismatch_rejected(tmp_path: Path) -> None:
    """Supplying embeddings with wrong dimensions raises 502 without writing."""
    store = _store_for(tmp_path, dimensions=16)
    doc_id = str(uuid.uuid4())
    chunk = _chunk(doc_id, "resume", "skills", 0, "Python")

    with pytest.raises(AppException) as exc_info:
        store.upsert_chunks([chunk], [[0.1] * 8])

    assert exc_info.value.status_code == 502
    assert store.count() == 0


def test_query_multi_document_ids_in_filter_dedup_conflict_and_empty(
    tmp_path: Path,
) -> None:
    """ChromaDB $in filter combines cleanly with document_type and section."""
    store = _store_for(tmp_path, dimensions=32)
    embedder = FakeEmbeddingProvider(dimensions=32)
    id_a = str(uuid.uuid4())
    id_b = str(uuid.uuid4())
    id_c = str(uuid.uuid4())
    jd_id = str(uuid.uuid4())

    chunks = [
        _chunk(id_a, "resume", "skills", 0, "Python FastAPI PostgreSQL"),
        _chunk(id_a, "resume", "education", 1, "B.Tech Computer Science"),
        _chunk(id_b, "resume", "skills", 0, "Python Docker Kubernetes"),
        _chunk(id_c, "resume", "skills", 0, "Python FastAPI PostgreSQL Docker"),
        _chunk(jd_id, "job_description", "skills", 0, "Python FastAPI PostgreSQL"),
    ]
    store.upsert_chunks(chunks, embedder.embed_documents([c.text for c in chunks]))

    q_vec = embedder.embed_query("Python FastAPI PostgreSQL")

    # Multi-ID $in combined with document_type and section excludes id_c and jd_id.
    hits = store.query(
        q_vec,
        top_k=10,
        document_type="resume",
        document_ids=[id_a, id_b, id_a],
        section="skills",
    )
    assert {h.document_id for h in hits} == {id_a, id_b}
    assert all(h.document_type == "resume" and h.section == "skills" for h in hits)

    # Single-ID list (with duplicates) behaves as exact single-ID filter.
    single_hits = store.query(
        q_vec,
        top_k=10,
        document_type="resume",
        document_ids=[id_b, id_b],
    )
    assert len(single_hits) == 1
    assert single_hits[0].document_id == id_b

    # Empty document_ids returns [] immediately.
    assert store.query(q_vec, top_k=5, document_ids=[]) == []

    # Conflicting document_id + document_ids raises HTTP 400.
    with pytest.raises(AppException) as exc_info:
        store.query(q_vec, top_k=5, document_id=id_a, document_ids=[id_b])
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "conflicting_document_filters"
