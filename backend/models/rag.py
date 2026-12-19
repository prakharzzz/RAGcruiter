"""Pydantic schemas for chunking, embedding, and vector retrieval."""

from typing import Literal
from pydantic import BaseModel, Field

DocumentType = Literal["resume", "job_description"]


class ChunkMetadata(BaseModel):
    """Metadata attached to each indexed text chunk (never contains raw PII)."""

    document_id: str = Field(..., min_length=1)
    document_type: DocumentType
    section: str = Field(..., min_length=1)
    chunk_index: int = Field(..., ge=0)


class TextChunk(BaseModel):
    """A section-aware text chunk ready for embedding and vector indexing."""

    chunk_id: str = Field(..., min_length=1)
    text: str = Field(..., min_length=1)
    metadata: ChunkMetadata


class IndexResult(BaseModel):
    """Summary returned after indexing or re-indexing a document in ChromaDB."""

    document_id: str
    document_type: DocumentType
    chunks_indexed: int = Field(..., ge=0)
    obsolete_chunks_deleted: int = Field(..., ge=0)


class VectorSearchResult(BaseModel):
    """A single semantic similarity search match returned from ChromaDB."""

    chunk_id: str
    document_id: str
    document_type: DocumentType
    section: str
    chunk_index: int = Field(..., ge=0)
    text: str
    distance: float
    score: float = Field(..., ge=0.0, le=1.0)


class BM25SearchResult(BaseModel):
    """A single lexical BM25 match returned from SQLite FTS5."""

    chunk_id: str
    document_id: str
    document_type: DocumentType
    section: str
    chunk_index: int = Field(..., ge=0)
    text: str
    bm25_score: float = Field(..., ge=0.0)


class HybridChunkResult(BaseModel):
    """A fused chunk-level result combining semantic and BM25 rankings via RRF."""

    chunk_id: str
    document_id: str
    document_type: DocumentType
    section: str
    chunk_index: int = Field(..., ge=0)
    text: str
    rrf_score: float = Field(..., ge=0.0)
    semantic_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    semantic_score: float | None = None
    bm25_score: float | None = None


class CandidateSearchResult(BaseModel):
    """Candidate-level hybrid ranking aggregated from fused resume chunks."""

    resume_id: str
    hybrid_score: float = Field(..., ge=0.0)
    retrieval_sources: list[Literal["semantic", "bm25"]]
    matched_chunk_count: int = Field(
        ...,
        ge=1,
        description=(
            "Number of fused chunks for this candidate retrieved into the hybrid "
            "candidate pool (not total stored chunks)."
        ),
    )
    evidence: list[HybridChunkResult] = Field(default_factory=list)
    ranking_reasons: list[str] = Field(
        default_factory=list,
        description="Verifiable factual reasons explaining retrieval and evidence selection.",
    )
