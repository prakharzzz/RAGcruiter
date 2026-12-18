"""Document indexing pipeline: anonymized text -> chunking -> hosted embeddings -> ChromaDB."""

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.rag import DocumentType, IndexResult
from backend.rag.chunker import chunk_text
from backend.rag.embeddings import EmbeddingProvider, get_embedding_provider
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import get_anonymized_resume

logger = get_logger(__name__)


def _index_document_text(
    *,
    document_id: str,
    document_type: DocumentType,
    text: str,
    settings: Settings,
    embedding_provider: EmbeddingProvider,
    vector_store: ChromaVectorStore,
) -> IndexResult:
    """Safely re-index a document without deleting old chunks until upsert succeeds."""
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

    # 1. Read existing chunk IDs before mutating anything.
    existing_ids = vector_store.get_existing_chunk_ids(
        document_id=document_id,
        document_type=document_type,
    )

    # 2. Generate all new embeddings; any provider failure aborts before touching ChromaDB.
    embeddings = embedding_provider.embed_documents([chunk.text for chunk in chunks])

    # 3. Upsert new chunks.
    vector_store.upsert_chunks(chunks, embeddings)

    # 4. Delete obsolete chunk IDs only after successful upsert.
    new_ids = {chunk.chunk_id for chunk in chunks}
    obsolete_ids = [cid for cid in existing_ids if cid not in new_ids]
    deleted_count = vector_store.delete_chunk_ids(obsolete_ids)

    logger.info(
        "Indexed document: document_id=%s document_type=%s chunks_indexed=%d obsolete_deleted=%d",
        document_id,
        document_type,
        len(chunks),
        deleted_count,
    )
    return IndexResult(
        document_id=document_id,
        document_type=document_type,
        chunks_indexed=len(chunks),
        obsolete_chunks_deleted=deleted_count,
    )


def index_anonymized_resume(
    resume_id: str,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> IndexResult:
    """Load an anonymized resume artifact and index its chunks in ChromaDB."""
    resolved_settings = settings or get_settings()
    artifact = get_anonymized_resume(resume_id=resume_id, settings=resolved_settings)
    provider = embedding_provider or get_embedding_provider(resolved_settings)
    store = vector_store or ChromaVectorStore(settings=resolved_settings)

    return _index_document_text(
        document_id=resume_id,
        document_type="resume",
        text=artifact.anonymized_text,
        settings=resolved_settings,
        embedding_provider=provider,
        vector_store=store,
    )


def index_job_description(
    jd_id: str,
    jd_text: str,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> IndexResult:
    """Chunk, embed, and index a job description in ChromaDB."""
    resolved_settings = settings or get_settings()
    provider = embedding_provider or get_embedding_provider(resolved_settings)
    store = vector_store or ChromaVectorStore(settings=resolved_settings)

    return _index_document_text(
        document_id=jd_id,
        document_type="job_description",
        text=jd_text,
        settings=resolved_settings,
        embedding_provider=provider,
        vector_store=store,
    )
