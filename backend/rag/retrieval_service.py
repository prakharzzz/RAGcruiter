"""Semantic retrieval service over ChromaDB using hosted query embeddings."""

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.rag import (
    CandidateSearchResult,
    DocumentType,
    HybridChunkResult,
    VectorSearchResult,
)
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import EmbeddingProvider, get_embedding_provider
from backend.rag.fusion import aggregate_candidates, fuse_results_rrf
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


def hybrid_search_resumes(
    query_text: str,
    top_k: int = 5,
    section: str | None = None,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> list[CandidateSearchResult]:
    """Run semantic + BM25 retrieval, fuse via RRF, and rank unique candidates."""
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
    pool_size = max(top_k, resolved_settings.hybrid_candidate_pool_size)

    provider = embedding_provider or get_embedding_provider(resolved_settings)
    v_store = vector_store or ChromaVectorStore(settings=resolved_settings)
    b_store = bm25_store or BM25Store(settings=resolved_settings)

    semantic_results = search_similar_chunks(
        query_text=query_text,
        top_k=pool_size,
        document_type="resume",
        section=section,
        settings=resolved_settings,
        embedding_provider=provider,
        vector_store=v_store,
    )
    bm25_results = b_store.search(
        query_text=query_text,
        top_k=pool_size,
        document_type="resume",
        section=section,
    )

    fused = fuse_results_rrf(
        semantic_results=semantic_results,
        bm25_results=bm25_results,
        rrf_k=resolved_settings.rrf_k,
        semantic_weight=resolved_settings.hybrid_semantic_weight,
        bm25_weight=resolved_settings.hybrid_bm25_weight,
    )
    candidates = aggregate_candidates(
        fused_chunks=fused,
        top_k=top_k,
        max_evidence=resolved_settings.max_evidence_per_candidate,
    )

    logger.info(
        "Hybrid resume search completed: candidates=%d semantic_hits=%d bm25_hits=%d",
        len(candidates),
        len(semantic_results),
        len(bm25_results),
    )
    return candidates


def hybrid_search_job_descriptions(
    query_text: str,
    top_k: int = 5,
    document_id: str | None = None,
    section: str | None = None,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
) -> list[HybridChunkResult]:
    """Run hybrid semantic + BM25 search strictly across job_description chunks."""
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
    pool_size = max(top_k, resolved_settings.hybrid_candidate_pool_size)

    provider = embedding_provider or get_embedding_provider(resolved_settings)
    v_store = vector_store or ChromaVectorStore(settings=resolved_settings)
    b_store = bm25_store or BM25Store(settings=resolved_settings)

    semantic_results = search_similar_chunks(
        query_text=query_text,
        top_k=pool_size,
        document_type="job_description",
        document_id=document_id,
        section=section,
        settings=resolved_settings,
        embedding_provider=provider,
        vector_store=v_store,
    )
    bm25_results = b_store.search(
        query_text=query_text,
        top_k=pool_size,
        document_type="job_description",
        document_id=document_id,
        section=section,
    )

    fused = fuse_results_rrf(
        semantic_results=semantic_results,
        bm25_results=bm25_results,
        rrf_k=resolved_settings.rrf_k,
        semantic_weight=resolved_settings.hybrid_semantic_weight,
        bm25_weight=resolved_settings.hybrid_bm25_weight,
    )
    results = fused[:top_k]

    logger.info(
        "Hybrid JD search completed: results=%d semantic_hits=%d bm25_hits=%d",
        len(results),
        len(semantic_results),
        len(bm25_results),
    )
    return results
