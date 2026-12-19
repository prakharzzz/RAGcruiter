"""Tests for persistent SQLite FTS5 BM25 store and technical-token normalization."""

from contextlib import closing
from pathlib import Path
import sqlite3
import uuid

import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.models.rag import ChunkMetadata, TextChunk
from backend.rag.bm25_store import BM25Store, build_fts5_query, normalize_text_for_bm25


def _bm25_for(tmp_path: Path) -> BM25Store:
    settings = Settings(
        _env_file=None,  # type: ignore[call-arg]
        bm25_persist_dir=str(tmp_path / "bm25"),
        bm25_db_filename="test_bm25.sqlite3",
    )
    return BM25Store(settings=settings)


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


def test_exact_keyword_and_technical_token_matching(tmp_path: Path) -> None:
    """Technical tokens like ASP.NET, .NET, C++, C#, Node.js, CI/CD, gRPC, ISO-27001 match."""
    store = _bm25_for(tmp_path)
    doc_cpp = str(uuid.uuid4())
    doc_csharp = str(uuid.uuid4())
    doc_aspnet = str(uuid.uuid4())
    doc_web = str(uuid.uuid4())

    store.upsert_chunks(
        [
            _chunk(doc_cpp, "resume", "skills", 0, "Systems programming in C++ and gRPC"),
            _chunk(doc_csharp, "resume", "skills", 0, "Enterprise APIs in C# and .NET"),
            _chunk(doc_aspnet, "resume", "skills", 0, "Web APIs in ASP.NET Core"),
            _chunk(
                doc_web,
                "resume",
                "skills",
                0,
                "Node.js, FastAPI, PostgreSQL, Pydantic v2, CI/CD, ISO-27001",
            ),
        ]
    )

    cpp_hits = store.search("C++")
    assert [h.document_id for h in cpp_hits] == [doc_cpp]

    csharp_hits = store.search("C#")
    assert [h.document_id for h in csharp_hits] == [doc_csharp]

    dotnet_hits = store.search(".NET")
    assert [h.document_id for h in dotnet_hits] == [doc_csharp]

    aspnet_hits = store.search("ASP.NET")
    assert [h.document_id for h in aspnet_hits] == [doc_aspnet]

    iso_hits = store.search("ISO-27001")
    assert [h.document_id for h in iso_hits] == [doc_web]

    cicd_hits = store.search("CI/CD gRPC")
    assert {h.document_id for h in cicd_hits} == {doc_web, doc_cpp}

    node_hits = store.search("Node.js FastAPI PostgreSQL")
    assert node_hits[0].document_id == doc_web
    assert "Pydantic v2" in node_hits[0].text


@pytest.mark.parametrize(
    "unsafe_query",
    [
        'FastAPI" OR 1=1; DROP TABLE chunks_meta;--',
        "C++ AND (OR NEAR) * -",
        '"""""',
        "   ",
        "",
    ],
)
def test_fts5_query_safety_never_raises_syntax_error(
    tmp_path: Path, unsafe_query: str
) -> None:
    """Malicious or malformed FTS5 syntax in queries is safely sanitized."""
    store = _bm25_for(tmp_path)
    doc_id = str(uuid.uuid4())
    store.upsert_chunks([_chunk(doc_id, "resume", "skills", 0, "Python FastAPI C++")])

    results = store.search(unsafe_query)
    assert isinstance(results, list)


def test_bm25_persistence_and_metadata_filters(tmp_path: Path) -> None:
    """BM25Store persists across restarts and supports document_type/document_id/section filters."""
    store = _bm25_for(tmp_path)
    resume_id = str(uuid.uuid4())
    jd_id = str(uuid.uuid4())

    store.upsert_chunks(
        [
            _chunk(resume_id, "resume", "skills", 0, "Python FastAPI PostgreSQL"),
            _chunk(resume_id, "resume", "experience", 1, "Built gRPC services"),
            _chunk(jd_id, "job_description", "requirements", 0, "Python FastAPI PostgreSQL"),
        ]
    )

    # Re-instantiate from disk
    reopened = _bm25_for(tmp_path)
    assert reopened.count() == 3

    resume_only = reopened.search("Python FastAPI", document_type="resume")
    assert len(resume_only) == 1
    assert resume_only[0].document_id == resume_id

    exp_only = reopened.search("gRPC", document_type="resume", section="experience")
    assert len(exp_only) == 1
    assert exp_only[0].section == "experience"


def test_bm25_upsert_idempotency_and_deletions(tmp_path: Path) -> None:
    """Upserting updates in place and deletion removes chunks cleanly."""
    store = _bm25_for(tmp_path)
    doc_id = str(uuid.uuid4())

    store.upsert_chunks(
        [
            _chunk(doc_id, "resume", "skills", 0, "Python FastAPI"),
            _chunk(doc_id, "resume", "experience", 1, "Docker Kubernetes"),
        ]
    )
    assert store.count() == 2

    # Idempotent update
    store.upsert_chunks([_chunk(doc_id, "resume", "skills", 0, "Python Django")])
    assert store.count() == 2
    assert store.search("FastAPI") == []
    assert len(store.search("Django")) == 1

    # Delete single chunk
    assert store.delete_chunk_ids([f"resume:{doc_id}:1"]) == 1
    assert store.get_existing_chunk_ids(doc_id, "resume") == [f"resume:{doc_id}:0"]

    # Delete remaining document chunks
    assert store.delete_document_chunks(doc_id, "resume") == 1
    assert store.count() == 0
    assert store.search("Django") == []


def test_empty_corpus_and_invalid_top_k(tmp_path: Path) -> None:
    """Empty corpus returns []; non-positive top_k raises 400 invalid_top_k."""
    store = _bm25_for(tmp_path)
    assert store.search("Python FastAPI") == []
    assert build_fts5_query("...") == ""
    assert "cpp" in normalize_text_for_bm25("C++")

    with pytest.raises(AppException) as exc_info:
        store.search("Python", top_k=0)
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "invalid_top_k"


@pytest.mark.parametrize(
    ("token", "document_text", "unrelated_text"),
    [
        ("C++", "Built low-latency engines in (C++ / STL)!!", "Basic C language pointers"),
        ("C#", "Backend services in c# and .NET", "Systems in C++"),
        ("F#", "Functional pipelines in F#!", "F1 telemetry function"),
        ("ASP.NET", "Web APIs with [ASP.NET] Core", "Enterprise .NET desktop aspect"),
        (".NET", "Microservices on .NET 8", "Neural network routing"),
        ("Node.js", "REST APIs in node.js, Express", "Cluster node management"),
        ("Next.js", "SSR frontend in Next.js 14", "Next step in pipeline"),
        ("Vue.js", "Admin UI in Vue.js 3", "Database view creation"),
        ("CI/CD", "Automated [CI/CD] pipelines", "Compact disc archive"),
        ("gRPC", "High-throughput gRPC services", "Remote procedure call"),
        ("Pydantic v2", "Validated schemas with Pydantic v2!", "SQLAlchemy v1 models"),
        ("ISO-27001", "Audited for iso-27001 compliance", "ISO 9001 quality manual"),
    ],
)
def test_technical_token_normalization_and_retrieval(
    tmp_path: Path,
    token: str,
    document_text: str,
    unrelated_text: str,
) -> None:
    """All 12 technical tokens normalize, match mixed-case/punctuation text, and avoid collisions."""
    store = _bm25_for(tmp_path)
    target_id = str(uuid.uuid4())
    other_id = str(uuid.uuid4())

    assert normalize_text_for_bm25(token) != ""
    store.upsert_chunks(
        [
            _chunk(target_id, "resume", "skills", 0, document_text),
            _chunk(other_id, "resume", "skills", 0, unrelated_text),
        ]
    )

    hits = store.search(token)
    assert len(hits) >= 1
    assert hits[0].document_id == target_id
    assert other_id not in [h.document_id for h in hits]


def test_legacy_journal_schema_migrates_preserving_all_records(tmp_path: Path) -> None:
    """Legacy index_journal without seq/created_at migrates cleanly and preserves records."""
    bm25_dir = tmp_path / "bm25"
    bm25_dir.mkdir(parents=True, exist_ok=True)
    db_path = bm25_dir / "test_bm25.sqlite3"

    with closing(sqlite3.connect(str(db_path))) as conn:
        with conn:
            conn.execute(
                """
                CREATE TABLE index_journal (
                    op_id TEXT PRIMARY KEY,
                    document_id TEXT NOT NULL,
                    document_type TEXT NOT NULL,
                    state TEXT NOT NULL,
                    target_chunk_ids_json TEXT NOT NULL,
                    obsolete_chunk_ids_json TEXT NOT NULL,
                    updated_at TEXT NOT NULL
                )
                """
            )
            conn.execute(
                """
                INSERT INTO index_journal VALUES (
                    'legacy-op-1', 'doc-1', 'resume', 'completed',
                    '["resume:doc-1:0"]', '[]', '2026-01-01T00:00:00+00:00'
                )
                """
            )
            conn.execute(
                """
                INSERT INTO index_journal VALUES (
                    'legacy-op-2', 'doc-2', 'resume', 'failed_cleanup',
                    '["resume:doc-2:0"]', '["resume:doc-2:1"]', '2026-01-02T00:00:00+00:00'
                )
                """
            )

    store = _bm25_for(tmp_path)
    all_ops = store.get_journal_ops()
    assert len(all_ops) == 2
    assert [op["op_id"] for op in all_ops] == ["legacy-op-1", "legacy-op-2"]
    assert all_ops[0]["seq"] < all_ops[1]["seq"]
    assert all_ops[0]["created_at"] == "2026-01-01T00:00:00+00:00"
    assert all_ops[1]["obsolete_chunk_ids_json"] == '["resume:doc-2:1"]'

    incomplete = store.get_incomplete_journal_ops()
    assert len(incomplete) == 1
    assert incomplete[0]["op_id"] == "legacy-op-2"


def test_fresh_database_initializes_with_seq_and_immutable_created_at(
    tmp_path: Path,
) -> None:
    """Fresh BM25Store creates seq and preserves created_at across state updates."""
    store = _bm25_for(tmp_path)
    store.record_journal_op(
        op_id="fresh-op-1",
        document_id="doc-fresh",
        document_type="resume",
        state="pending_chroma",
        target_chunk_ids=["resume:doc-fresh:0"],
        obsolete_chunk_ids=[],
    )
    first_read = store.get_journal_ops(document_id="doc-fresh")[0]
    created_at = first_read["created_at"]
    seq = first_read["seq"]
    assert seq == 1

    store.record_journal_op(
        op_id="fresh-op-1",
        document_id="doc-fresh",
        document_type="resume",
        state="completed",
        target_chunk_ids=["resume:doc-fresh:0"],
        obsolete_chunk_ids=[],
    )
    second_read = store.get_journal_ops(document_id="doc-fresh")[0]
    assert second_read["seq"] == seq
    assert second_read["created_at"] == created_at
    assert second_read["state"] == "completed"


@pytest.mark.parametrize(
    ("bad_doc_id", "bad_doc_type", "bad_targets", "bad_obsolete"),
    [
        ("doc-other", "resume", ["resume:doc-1:0"], ["resume:doc-1:1"]),
        ("doc-1", "job_description", ["resume:doc-1:0"], ["resume:doc-1:1"]),
        ("doc-1", "resume", ["resume:doc-1:0", "resume:doc-1:2"], ["resume:doc-1:1"]),
        ("doc-1", "resume", ["resume:doc-1:0"], ["resume:doc-1:99"]),
    ],
)
def test_record_journal_op_rejects_mismatched_immutable_metadata(
    tmp_path: Path,
    bad_doc_id: str,
    bad_doc_type: str,
    bad_targets: list[str],
    bad_obsolete: list[str],
) -> None:
    """Reusing op_id with differing immutable metadata raises 409 and leaves record intact."""
    store = _bm25_for(tmp_path)
    store.record_journal_op(
        op_id="op-immutable-1",
        document_id="doc-1",
        document_type="resume",
        state="pending_chroma",
        target_chunk_ids=["resume:doc-1:0"],
        obsolete_chunk_ids=["resume:doc-1:1"],
    )
    original = store.get_journal_ops(document_id="doc-1")[0]

    with pytest.raises(AppException) as exc_info:
        store.record_journal_op(
            op_id="op-immutable-1",
            document_id=bad_doc_id,
            document_type=bad_doc_type,  # type: ignore[arg-type]
            state="completed",
            target_chunk_ids=bad_targets,
            obsolete_chunk_ids=bad_obsolete,
        )

    assert exc_info.value.status_code == 409
    assert exc_info.value.code == "journal_op_mismatch"
    after = store.get_journal_ops(document_id="doc-1")[0]
    assert after == original


def test_search_multi_document_ids_in_filter_dedup_conflict_and_empty(
    tmp_path: Path,
) -> None:
    """BM25Store filters by parameterized IN (?, ...) alongside document_type and section."""
    store = _bm25_for(tmp_path)
    id_a = str(uuid.uuid4())
    id_b = str(uuid.uuid4())
    id_c = str(uuid.uuid4())
    jd_id = str(uuid.uuid4())

    store.upsert_chunks(
        [
            _chunk(id_a, "resume", "skills", 0, "Python FastAPI PostgreSQL"),
            _chunk(id_a, "resume", "education", 1, "Bachelor of Technology"),
            _chunk(id_b, "resume", "skills", 0, "Python Docker Kubernetes"),
            _chunk(id_c, "resume", "skills", 0, "Python FastAPI PostgreSQL"),
            _chunk(jd_id, "job_description", "skills", 0, "Python FastAPI PostgreSQL"),
        ]
    )

    hits = store.search(
        "Python FastAPI",
        top_k=10,
        document_type="resume",
        document_ids=[id_a, id_b, id_a],
        section="skills",
    )
    assert {h.document_id for h in hits} == {id_a, id_b}
    assert all(h.document_type == "resume" and h.section == "skills" for h in hits)

    single_hits = store.search(
        "Python",
        top_k=10,
        document_type="resume",
        document_ids=[id_b, id_b],
    )
    assert len(single_hits) == 1
    assert single_hits[0].document_id == id_b

    assert store.search("Python", top_k=5, document_ids=[]) == []

    with pytest.raises(AppException) as exc_info:
        store.search("Python", top_k=5, document_id=id_a, document_ids=[id_b])
    assert exc_info.value.status_code == 400
    assert exc_info.value.code == "conflicting_document_filters"
