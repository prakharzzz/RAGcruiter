"""Document indexing pipeline synchronizing ChromaDB and SQLite FTS5 BM25.

Concurrency & Deployment Constraint:
- Per-document locking uses process-local ``threading.Lock`` instances managed with
  reference counting. This guarantees thread-level safety **only when running a single
  application worker**.
- This locking mechanism is **NOT multiprocess-safe**. Before deploying with multiple
  Uvicorn/Gunicorn workers, process-safe coordination (such as database or distributed
  locking) must be implemented and tested.
"""

from contextlib import contextmanager
from dataclasses import dataclass
import json
import threading
from typing import Iterator
import uuid

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.rag import DocumentType, IndexResult
from backend.rag.bm25_store import BM25Store
from backend.rag.chunker import chunk_text
from backend.rag.embeddings import EmbeddingProvider, get_embedding_provider
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import get_anonymized_resume

logger = get_logger(__name__)


@dataclass
class _RefCountedLock:
    """Reference-counted per-document lock entry for bounded registry lifecycle."""

    lock: threading.Lock
    ref_count: int = 0


_DOC_LOCKS_GUARD = threading.Lock()
_DOC_LOCKS: dict[tuple[str, str], _RefCountedLock] = {}


@contextmanager
def _document_lock(
    document_type: DocumentType, document_id: str
) -> Iterator[None]:
    """Acquire a per-document lock in the current worker process and clean up when idle."""
    key = (document_type, document_id)
    with _DOC_LOCKS_GUARD:
        entry = _DOC_LOCKS.get(key)
        if entry is None:
            entry = _RefCountedLock(lock=threading.Lock(), ref_count=0)
            _DOC_LOCKS[key] = entry
        entry.ref_count += 1

    acquired = False
    try:
        acquired = entry.lock.acquire()
        yield
    finally:
        if acquired:
            entry.lock.release()
        with _DOC_LOCKS_GUARD:
            entry.ref_count -= 1
            if entry.ref_count == 0 and _DOC_LOCKS.get(key) is entry:
                del _DOC_LOCKS[key]


def _index_document_text(
    *,
    document_id: str,
    document_type: DocumentType,
    text: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    vector_store: ChromaVectorStore,
    bm25_store: BM25Store,
) -> IndexResult:
    """Safely index a document into ChromaDB and BM25 using an operation journal.

    Note: ChromaDB and SQLite are separate stores and are not updated in a single
    atomic transaction; the operation journal records progress so ``reconcile_indexes``
    can repair partial cross-store failures.
    """
    if not text or not text.strip():
        raise AppException(
            message="Cannot index empty or whitespace-only document text.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="empty_input",
        )

    with _document_lock(document_type, document_id):
        return _index_document_text_locked(
            document_id=document_id,
            document_type=document_type,
            text=text,
            settings=settings,
            embedding_provider=embedding_provider,
            vector_store=vector_store,
            bm25_store=bm25_store,
        )


def _index_document_text_locked(
    *,
    document_id: str,
    document_type: DocumentType,
    text: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    vector_store: ChromaVectorStore,
    bm25_store: BM25Store,
) -> IndexResult:
    """Execute serialized indexing steps while holding the per-document lock."""
    if not text or not text.strip():
        raise AppException(
            message="Cannot index empty or whitespace-only document text.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="empty_input",
        )

    chunks = chunk_text(
        text=text,
        document_id=document_id,
        document_type=document_type,
        settings=settings,
    )
    new_id_list = [chunk.chunk_id for chunk in chunks]
    new_id_set = set(new_id_list)

    # 1. Read existing IDs from both stores before mutating anything.
    existing_chroma_ids = vector_store.get_existing_chunk_ids(
        document_id=document_id,
        document_type=document_type,
    )
    existing_bm25_ids = bm25_store.get_existing_chunk_ids(
        document_id=document_id,
        document_type=document_type,
    )
    obsolete_chroma_ids = [cid for cid in existing_chroma_ids if cid not in new_id_set]
    obsolete_bm25_ids = [cid for cid in existing_bm25_ids if cid not in new_id_set]
    all_obsolete = list(dict.fromkeys(obsolete_chroma_ids + obsolete_bm25_ids))

    # 2. Generate all new embeddings; any provider failure aborts before touching stores.
    embeddings = embedding_provider.embed_documents([chunk.text for chunk in chunks])

    op_id = str(uuid.uuid4())
    bm25_store.record_journal_op(
        op_id=op_id,
        document_id=document_id,
        document_type=document_type,
        state="pending_chroma",
        target_chunk_ids=new_id_list,
        obsolete_chunk_ids=all_obsolete,
    )

    # 3. Upsert into ChromaDB.
    try:
        vector_store.upsert_chunks(chunks, embeddings)
    except Exception as exc:
        bm25_store.record_journal_op(
            op_id=op_id,
            document_id=document_id,
            document_type=document_type,
            state="failed_chroma",
            target_chunk_ids=new_id_list,
            obsolete_chunk_ids=all_obsolete,
        )
        if isinstance(exc, AppException):
            raise
        raise AppException(
            message="Vector store upsert failed during indexing.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="vector_store_error",
        ) from exc

    bm25_store.record_journal_op(
        op_id=op_id,
        document_id=document_id,
        document_type=document_type,
        state="chroma_upserted",
        target_chunk_ids=new_id_list,
        obsolete_chunk_ids=all_obsolete,
    )

    # 4. Upsert into BM25Store.
    try:
        bm25_store.upsert_chunks(chunks)
    except Exception as exc:
        bm25_store.record_journal_op(
            op_id=op_id,
            document_id=document_id,
            document_type=document_type,
            state="failed_bm25",
            target_chunk_ids=new_id_list,
            obsolete_chunk_ids=all_obsolete,
        )
        logger.error(
            "BM25 upsert failed after ChromaDB upsert: op_id=%s document_id=%s error=%s",
            op_id,
            document_id,
            type(exc).__name__,
        )
        if isinstance(exc, AppException):
            raise
        raise AppException(
            message="Lexical index update failed; reconciliation is required.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="bm25_store_error",
        ) from exc

    bm25_store.record_journal_op(
        op_id=op_id,
        document_id=document_id,
        document_type=document_type,
        state="bm25_upserted",
        target_chunk_ids=new_id_list,
        obsolete_chunk_ids=all_obsolete,
    )

    # 5. Delete obsolete chunk IDs only after both stores have replacement data.
    try:
        deleted_chroma = vector_store.delete_chunk_ids(obsolete_chroma_ids)
        deleted_bm25 = bm25_store.delete_chunk_ids(obsolete_bm25_ids)
    except Exception as exc:
        bm25_store.record_journal_op(
            op_id=op_id,
            document_id=document_id,
            document_type=document_type,
            state="failed_cleanup",
            target_chunk_ids=new_id_list,
            obsolete_chunk_ids=all_obsolete,
        )
        logger.error(
            "Obsolete chunk cleanup failed: op_id=%s document_id=%s error=%s",
            op_id,
            document_id,
            type(exc).__name__,
        )
        if isinstance(exc, AppException):
            raise
        raise AppException(
            message="Obsolete chunk cleanup failed; reconciliation is required.",
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="obsolete_cleanup_error",
        ) from exc

    obsolete_deleted = max(deleted_chroma, deleted_bm25)

    bm25_store.record_journal_op(
        op_id=op_id,
        document_id=document_id,
        document_type=document_type,
        state="completed",
        target_chunk_ids=new_id_list,
        obsolete_chunk_ids=all_obsolete,
    )

    logger.info(
        "Indexed document: document_id=%s document_type=%s chunks_indexed=%d obsolete_deleted=%d",
        document_id,
        document_type,
        len(chunks),
        obsolete_deleted,
    )
    return IndexResult(
        document_id=document_id,
        document_type=document_type,
        chunks_indexed=len(chunks),
        obsolete_chunks_deleted=obsolete_deleted,
    )


def _reconcile_single_document_locked(
    *,
    doc_id: str,
    doc_type: DocumentType,
    v_store: ChromaVectorStore,
    b_store: BM25Store,
) -> dict[str, int]:
    """Reconcile journal operations and drift for one document under its document lock."""
    bm25_repaired = 0
    bm25_orphans_removed = 0
    obsolete_chunks_cleaned = 0
    incomplete_ops_resolved = 0
    superseded_ops_marked = 0
    incomplete_ops_failed = 0

    doc_ops = b_store.get_journal_ops(document_id=doc_id, document_type=doc_type)

    rollback_pending_ops = [
        op for op in doc_ops if str(op["state"]) == "rollback_pending"
    ]
    if rollback_pending_ops:
        # Deletion-only recovery takes precedence over ordinary journal ops and drift repair.
        chroma_ok = False
        bm25_ok = False
        try:
            obsolete_chunks_cleaned += v_store.delete_document_chunks(
                document_id=doc_id,
                document_type=doc_type,
            )
            chroma_ok = True
        except Exception as exc:
            logger.warning(
                "Rollback recovery ChromaDB cleanup failed: document_id=%s error=%s",
                doc_id,
                type(exc).__name__,
            )
        try:
            obsolete_chunks_cleaned += b_store.delete_document_chunks(
                document_id=doc_id,
                document_type=doc_type,
            )
            bm25_ok = True
        except Exception as exc:
            logger.warning(
                "Rollback recovery BM25 cleanup failed: document_id=%s error=%s",
                doc_id,
                type(exc).__name__,
            )

        if chroma_ok and bm25_ok:
            all_rolled_back = True
            for op in rollback_pending_ops:
                op_id = str(op["op_id"])
                try:
                    target_ids = list(json.loads(str(op["target_chunk_ids_json"])))
                    obsolete_ids = list(json.loads(str(op["obsolete_chunk_ids_json"])))
                    b_store.record_journal_op(
                        op_id=op_id,
                        document_id=doc_id,
                        document_type=doc_type,
                        state="rolled_back",
                        target_chunk_ids=target_ids,
                        obsolete_chunk_ids=obsolete_ids,
                    )
                    incomplete_ops_resolved += 1
                except Exception as exc:
                    all_rolled_back = False
                    incomplete_ops_failed += 1
                    logger.error(
                        "Failed to mark rollback_pending op rolled_back: op_id=%s document_id=%s error=%s",
                        op_id,
                        doc_id,
                        type(exc).__name__,
                    )

            if all_rolled_back:
                # Supersede any other non-terminal ops belonging to the rolled-back document
                # so subsequent reconcile_indexes() passes cannot replay them or fail forever.
                # Genuinely successful ('completed') historical ops are strictly preserved.
                for op in doc_ops:
                    if str(op["state"]) in {
                        "completed",
                        "superseded",
                        "rolled_back",
                        "rollback_pending",
                    }:
                        continue
                    op_id = str(op["op_id"])
                    try:
                        target_ids = list(json.loads(str(op["target_chunk_ids_json"])))
                        obsolete_ids = list(json.loads(str(op["obsolete_chunk_ids_json"])))
                        b_store.record_journal_op(
                            op_id=op_id,
                            document_id=doc_id,
                            document_type=doc_type,
                            state="superseded",
                            target_chunk_ids=target_ids,
                            obsolete_chunk_ids=obsolete_ids,
                        )
                        superseded_ops_marked += 1
                    except Exception as exc:
                        incomplete_ops_failed += 1
                        logger.error(
                            "Failed to supersede stale op after rollback: op_id=%s document_id=%s error=%s",
                            op_id,
                            doc_id,
                            type(exc).__name__,
                        )
        else:
            incomplete_ops_failed += len(rollback_pending_ops)

        return {
            "bm25_repaired": bm25_repaired,
            "bm25_orphans_removed": bm25_orphans_removed,
            "obsolete_chunks_cleaned": obsolete_chunks_cleaned,
            "incomplete_ops_resolved": incomplete_ops_resolved,
            "superseded_ops_marked": superseded_ops_marked,
            "incomplete_ops_failed": incomplete_ops_failed,
        }

    # 1. Process incomplete journal operations in immutable seq order.
    for idx, op in enumerate(doc_ops):
        state = str(op["state"])
        if state in {"completed", "superseded", "rolled_back"}:
            continue

        op_id = str(op["op_id"])
        try:
            target_ids = list(json.loads(str(op["target_chunk_ids_json"])))
            obsolete_ids = list(json.loads(str(op["obsolete_chunk_ids_json"])))
        except (ValueError, TypeError) as exc:
            incomplete_ops_failed += 1
            logger.error(
                "Corrupt journal payload: op_id=%s document_id=%s error=%s",
                op_id,
                doc_id,
                type(exc).__name__,
            )
            continue

        newer_ops = doc_ops[idx + 1 :]

        if any(
            str(n["state"])
            in {
                "completed",
                "rolled_back",
                "bm25_upserted",
                "chroma_upserted",
                "failed_cleanup",
            }
            for n in newer_ops
        ):
            b_store.record_journal_op(
                op_id=op_id,
                document_id=doc_id,
                document_type=doc_type,
                state="superseded",
                target_chunk_ids=target_ids,
                obsolete_chunk_ids=obsolete_ids,
            )
            superseded_ops_marked += 1
            continue

        if state in {"pending_chroma", "failed_chroma"}:
            incomplete_ops_failed += 1
            continue

        protected_ids: set[str] = set()
        for newer in newer_ops:
            try:
                protected_ids.update(json.loads(str(newer["target_chunk_ids_json"])))
            except (ValueError, TypeError):
                pass

        safe_obsolete_ids = [cid for cid in obsolete_ids if cid not in protected_ids]

        try:
            if safe_obsolete_ids:
                obsolete_set = set(safe_obsolete_ids)
                existing_chroma_obsolete = [
                    cid
                    for cid in v_store.get_existing_chunk_ids(doc_id, doc_type)
                    if cid in obsolete_set
                ]
                existing_bm25_obsolete = [
                    cid
                    for cid in b_store.get_existing_chunk_ids(doc_id, doc_type)
                    if cid in obsolete_set
                ]
                if existing_chroma_obsolete:
                    obsolete_chunks_cleaned += v_store.delete_chunk_ids(
                        existing_chroma_obsolete
                    )
                if existing_bm25_obsolete:
                    obsolete_chunks_cleaned += b_store.delete_chunk_ids(
                        existing_bm25_obsolete
                    )

            doc_chroma_chunks = {
                chunk.chunk_id: chunk
                for chunk in v_store.get_chunks(
                    document_id=doc_id, document_type=doc_type
                )
            }
            doc_bm25_ids = set(b_store.get_existing_chunk_ids(doc_id, doc_type))

            missing_targets_in_bm25 = [
                doc_chroma_chunks[tid]
                for tid in target_ids
                if tid in doc_chroma_chunks and tid not in doc_bm25_ids
            ]
            if missing_targets_in_bm25:
                b_store.upsert_chunks(missing_targets_in_bm25)
                bm25_repaired += len(missing_targets_in_bm25)

            final_chroma_ids = set(v_store.get_existing_chunk_ids(doc_id, doc_type))
            final_bm25_ids = set(b_store.get_existing_chunk_ids(doc_id, doc_type))
            targets_present = all(
                tid in final_chroma_ids and tid in final_bm25_ids
                for tid in target_ids
            )
            unblocked = not (set(obsolete_ids) & protected_ids)
            obsolete_gone = not (
                (final_chroma_ids & set(safe_obsolete_ids))
                or (final_bm25_ids & set(safe_obsolete_ids))
            )

            if targets_present and obsolete_gone and unblocked:
                b_store.record_journal_op(
                    op_id=op_id,
                    document_id=doc_id,
                    document_type=doc_type,
                    state="completed",
                    target_chunk_ids=target_ids,
                    obsolete_chunk_ids=obsolete_ids,
                )
                incomplete_ops_resolved += 1
            else:
                incomplete_ops_failed += 1
        except Exception as exc:
            incomplete_ops_failed += 1
            logger.error(
                "Journal reconciliation failed: op_id=%s document_id=%s error=%s",
                op_id,
                doc_id,
                type(exc).__name__,
            )

    # 2. Ordinary drift repair using ChromaDB as source of truth, respecting
    # target IDs protected by any remaining unresolved journal operations.
    protected_from_drift: set[str] = set()
    for unresolved in b_store.get_journal_ops(document_id=doc_id, document_type=doc_type):
        if str(unresolved["state"]) in {"completed", "superseded", "rolled_back"}:
            continue
        try:
            protected_from_drift.update(
                json.loads(str(unresolved["target_chunk_ids_json"]))
            )
        except (ValueError, TypeError):
            pass

    chroma_chunks = v_store.get_chunks(document_id=doc_id, document_type=doc_type)
    chroma_by_id = {chunk.chunk_id: chunk for chunk in chroma_chunks}
    bm25_ids = set(b_store.get_existing_chunk_ids(document_id=doc_id, document_type=doc_type))

    missing_in_bm25 = [
        chunk for cid, chunk in chroma_by_id.items() if cid not in bm25_ids
    ]
    orphans_in_bm25 = [
        cid
        for cid in bm25_ids
        if cid not in chroma_by_id and cid not in protected_from_drift
    ]

    if missing_in_bm25:
        b_store.upsert_chunks(missing_in_bm25)
        bm25_repaired += len(missing_in_bm25)
    if orphans_in_bm25:
        bm25_orphans_removed += b_store.delete_chunk_ids(orphans_in_bm25)

    return {
        "bm25_repaired": bm25_repaired,
        "bm25_orphans_removed": bm25_orphans_removed,
        "obsolete_chunks_cleaned": obsolete_chunks_cleaned,
        "incomplete_ops_resolved": incomplete_ops_resolved,
        "superseded_ops_marked": superseded_ops_marked,
        "incomplete_ops_failed": incomplete_ops_failed,
    }


def reconcile_indexes(
    document_id: str | None = None,
    document_type: DocumentType | None = None,
    settings: Settings | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> dict[str, int]:
    """Journal-aware reconciliation between ChromaDB and BM25Store under document locks."""
    resolved_settings = settings or get_settings()
    v_store = vector_store or ChromaVectorStore(settings=resolved_settings)
    b_store = bm25_store or BM25Store(settings=resolved_settings)

    doc_keys: set[tuple[str, DocumentType]] = set()
    if document_id is not None and document_type is not None:
        doc_keys.add((document_id, document_type))
    else:
        for op in b_store.get_journal_ops(
            document_id=document_id, document_type=document_type
        ):
            doc_keys.add(
                (str(op["document_id"]), op["document_type"])  # type: ignore[arg-type]
            )
        for chunk in v_store.get_chunks(
            document_id=document_id, document_type=document_type
        ):
            doc_keys.add((chunk.metadata.document_id, chunk.metadata.document_type))
        for cid in b_store.get_existing_chunk_ids(
            document_id=document_id, document_type=document_type
        ):
            parts = cid.split(":", 2)
            if len(parts) == 3 and parts[0] in ("resume", "job_description"):
                doc_keys.add((parts[1], parts[0]))  # type: ignore[arg-type]

    totals = {
        "bm25_repaired": 0,
        "bm25_orphans_removed": 0,
        "obsolete_chunks_cleaned": 0,
        "incomplete_ops_resolved": 0,
        "superseded_ops_marked": 0,
        "incomplete_ops_failed": 0,
    }

    for doc_id, doc_type in sorted(doc_keys, key=lambda item: (item[1], item[0])):
        with _document_lock(doc_type, doc_id):
            part = _reconcile_single_document_locked(
                doc_id=doc_id,
                doc_type=doc_type,
                v_store=v_store,
                b_store=b_store,
            )
        for key, value in part.items():
            totals[key] += value

    logger.info("Reconciled ChromaDB and BM25 indexes: %s", totals)
    return totals


def index_anonymized_resume(
    resume_id: str,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> IndexResult:
    """Load the latest anonymized resume artifact under lock and index into both stores."""
    resolved_settings = settings or get_settings()
    provider = embedding_provider or get_embedding_provider(resolved_settings)
    v_store = vector_store or ChromaVectorStore(settings=resolved_settings)
    b_store = bm25_store or BM25Store(settings=resolved_settings)

    with _document_lock("resume", resume_id):
        artifact = get_anonymized_resume(resume_id=resume_id, settings=resolved_settings)
        return _index_document_text_locked(
            document_id=resume_id,
            document_type="resume",
            text=artifact.anonymized_text,
            settings=resolved_settings,
            embedding_provider=provider,
            vector_store=v_store,
            bm25_store=b_store,
        )


def index_job_description(
    jd_id: str,
    jd_text: str,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> IndexResult:
    """Chunk, embed, and index a job description under the per-document lock.

    Freshness note: Because ``jd_text`` is supplied directly by the caller (rather than
    loaded from a canonical JD artifact store by ID), the lock serializes concurrent
    writes in a single worker process, and callers are responsible for passing the
    latest JD text.
    """
    resolved_settings = settings or get_settings()
    provider = embedding_provider or get_embedding_provider(resolved_settings)
    v_store = vector_store or ChromaVectorStore(settings=resolved_settings)
    b_store = bm25_store or BM25Store(settings=resolved_settings)

    return _index_document_text(
        document_id=jd_id,
        document_type="job_description",
        text=jd_text,
        settings=resolved_settings,
        embedding_provider=provider,
        vector_store=v_store,
        bm25_store=b_store,
    )


def rollback_indexed_document(
    document_id: str,
    document_type: DocumentType,
    settings: Settings | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> None:
    """Remove partial chunks from both stores and record rolled_back or rollback_pending."""
    resolved_settings = settings or get_settings()
    v_store = vector_store or ChromaVectorStore(settings=resolved_settings)
    b_store = bm25_store or BM25Store(settings=resolved_settings)

    with _document_lock(document_type, document_id):
        chroma_ok = False
        bm25_ok = False

        try:
            v_store.delete_document_chunks(
                document_id=document_id,
                document_type=document_type,
            )
            chroma_ok = True
        except Exception as exc:
            logger.warning(
                "Failed to clean up ChromaDB chunks during rollback document_id=%s error_type=%s",
                document_id,
                type(exc).__name__,
            )

        try:
            b_store.delete_document_chunks(
                document_id=document_id,
                document_type=document_type,
            )
            bm25_ok = True
        except Exception as exc:
            logger.warning(
                "Failed to clean up BM25 chunks during rollback document_id=%s error_type=%s",
                document_id,
                type(exc).__name__,
            )

        target_state = "rolled_back" if (chroma_ok and bm25_ok) else "rollback_pending"

        for op in b_store.get_journal_ops(
            document_id=document_id,
            document_type=document_type,
        ):
            state = str(op["state"])
            if state in {"completed", "superseded", "rolled_back"}:
                continue
            try:
                target_ids = list(json.loads(str(op["target_chunk_ids_json"])))
                obsolete_ids = list(json.loads(str(op["obsolete_chunk_ids_json"])))
                b_store.record_journal_op(
                    op_id=str(op["op_id"]),
                    document_id=document_id,
                    document_type=document_type,
                    state=target_state,
                    target_chunk_ids=target_ids,
                    obsolete_chunk_ids=obsolete_ids,
                )
            except Exception as exc:
                logger.warning(
                    "Failed to update journal op state=%s op_id=%s document_id=%s error_type=%s",
                    target_state,
                    op.get("op_id"),
                    document_id,
                    type(exc).__name__,
                )
