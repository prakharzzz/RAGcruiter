"""Semantic retrieval service over ChromaDB using hosted query embeddings."""

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.rag import DocumentType, VectorSearchResult
from backend.rag.embeddings import EmbeddingProvider, get_embedding_provider
from backend.rag.vector_store import ChromaVectorStore

logger = get_logger(__name__)


def search_similar_chunks(
    query_text: str,
    top_k: int = 5,
    document_type: DocumentType | None = None,
    document_id: str | None = None,
    section: str | None = None,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> list[VectorSearchResult]:
    """Embed a query string and retrieve semantically similar chunks from ChromaDB."""
    if not query_text or not query_text.strip():
        raise AppException(
            message="Query text cannot be empty.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="empty_input",
        )
    if top_k <= 0:
        raise AppException(
            message="top_k must be greater than zero.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_top_k",
        )

    resolved_settings = settings or get_settings()
    provider = embedding_provider or get_embedding_provider(resolved_settings)
    store = vector_store or ChromaVectorStore(settings=resolved_settings)

    query_vector = provider.embed_query(query_text)
    results = store.query(
        query_embedding=query_vector,
        top_k=top_k,
        document_type=document_type,
        document_id=document_id,
        section=section,
    )

    logger.info(
        "Semantic search completed: document_type=%s results=%d",
        document_type or "all",
        len(results),
    )
    return results


def search_resumes_for_job_description(
    jd_text: str,
    top_k: int = 5,
    section: str | None = None,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
) -> list[VectorSearchResult]:
    """Retrieve the most semantically relevant anonymized resume chunks for a JD."""
    return search_similar_chunks(
        query_text=jd_text,
        top_k=top_k,
        document_type="resume",
        section=section,
        settings=settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
    )
