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
