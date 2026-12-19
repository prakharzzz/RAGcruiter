"""Persistent ChromaDB vector store wrapper with explicit hosted embeddings."""

from pathlib import Path
from typing import Any

import chromadb
from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.rag import ChunkMetadata, DocumentType, TextChunk, VectorSearchResult
from backend.rag.embeddings import validate_embedding_vectors

logger = get_logger(__name__)


def _build_where_filter(
    document_type: DocumentType | None = None,
    document_id: str | None = None,
    document_ids: list[str] | None = None,
    section: str | None = None,
) -> dict[str, Any] | None:
    """Build a ChromaDB metadata filter dictionary."""
    if document_id is not None and document_ids is not None:
        raise AppException(
            message="Specify either document_id or document_ids, not both.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="conflicting_document_filters",
        )

    clauses: list[dict[str, Any]] = []
    if document_type is not None:
        clauses.append({"document_type": {"$eq": document_type}})
    if document_id is not None:
        clauses.append({"document_id": {"$eq": document_id}})
    elif document_ids is not None:
        unique_ids = list(dict.fromkeys(document_ids))
        if len(unique_ids) == 1:
            clauses.append({"document_id": {"$eq": unique_ids[0]}})
        elif len(unique_ids) > 1:
            clauses.append({"document_id": {"$in": unique_ids}})
    if section is not None:
        clauses.append({"section": {"$eq": section}})

    if not clauses:
        return None
    if len(clauses) == 1:
        return clauses[0]
    return {"$and": clauses}


class ChromaVectorStore:
    """Persistent ChromaDB collection wrapper that never uses local auto-embeddings."""

    def __init__(self, settings: Settings | None = None) -> None:
        self._settings = settings or get_settings()
        persist_dir = Path(self._settings.chroma_persist_dir)
        persist_dir.mkdir(parents=True, exist_ok=True)

        self._client = chromadb.PersistentClient(path=str(persist_dir))
        self._collection = self._client.get_or_create_collection(
            name=self._settings.chroma_collection_name,
            embedding_function=None,
            metadata={"hnsw:space": "cosine"},
        )

    def get_existing_chunk_ids(
        self,
        document_id: str,
        document_type: DocumentType | None = None,
    ) -> list[str]:
        """Return all stored chunk IDs belonging to a document."""
        where = _build_where_filter(
            document_type=document_type,
            document_id=document_id,
        )
        result = self._collection.get(where=where, include=[])
        return list(result.get("ids") or [])

    def get_chunks(
        self,
        document_id: str | None = None,
        document_type: DocumentType | None = None,
    ) -> list[TextChunk]:
        """Retrieve stored TextChunks from ChromaDB for reconciliation."""
        where = _build_where_filter(
            document_type=document_type,
            document_id=document_id,
        )
        raw = self._collection.get(where=where, include=["documents", "metadatas"])
        ids = raw.get("ids") or []
        documents = raw.get("documents") or []
        metadatas = raw.get("metadatas") or []

        chunks: list[TextChunk] = []
        for chunk_id, doc_text, meta in zip(ids, documents, metadatas):
            chunks.append(
                TextChunk(
                    chunk_id=str(chunk_id),
                    text=str(doc_text),
                    metadata=ChunkMetadata(
                        document_id=str(meta["document_id"]),
                        document_type=meta["document_type"],  # type: ignore[arg-type]
                        section=str(meta["section"]),
                        chunk_index=int(meta["chunk_index"]),
                    ),
                )
            )
        return chunks

    def upsert_chunks(
        self,
        chunks: list[TextChunk],
        embeddings: list[list[float]],
    ) -> None:
        """Upsert text chunks and their pre-computed hosted embeddings."""
        if not chunks:
            return

        validated_embeddings = validate_embedding_vectors(
            embeddings,
            expected_count=len(chunks),
            expected_dimensions=self._settings.embedding_dimensions,
        )

        self._collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=validated_embeddings,
            metadatas=[chunk.metadata.model_dump() for chunk in chunks],
        )

    def delete_chunk_ids(self, chunk_ids: list[str]) -> int:
        """Delete specific chunk IDs and return the number deleted."""
        if not chunk_ids:
            return 0
        self._collection.delete(ids=chunk_ids)
        return len(chunk_ids)

    def delete_document_chunks(
        self,
        document_id: str,
        document_type: DocumentType | None = None,
    ) -> int:
        """Delete all chunks belonging to a document and return the count removed."""
        existing_ids = self.get_existing_chunk_ids(
            document_id=document_id,
            document_type=document_type,
        )
        return self.delete_chunk_ids(existing_ids)

    def query(
        self,
        query_embedding: list[float],
        top_k: int = 5,
        document_type: DocumentType | None = None,
        document_id: str | None = None,
        document_ids: list[str] | None = None,
        section: str | None = None,
    ) -> list[VectorSearchResult]:
        """Query similar chunks using an explicit query embedding and metadata filters."""
        if top_k <= 0:
            raise AppException(
                message="top_k must be greater than zero.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_top_k",
            )
        if document_id is not None and document_ids is not None:
            raise AppException(
                message="Specify either document_id or document_ids, not both.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="conflicting_document_filters",
            )
        unique_doc_ids = (
            list(dict.fromkeys(document_ids)) if document_ids is not None else None
        )
        if unique_doc_ids is not None and not unique_doc_ids:
            return []

        validated_query = validate_embedding_vectors(
            [query_embedding],
            expected_count=1,
            expected_dimensions=self._settings.embedding_dimensions,
        )[0]

        total_count = self._collection.count()
        if total_count == 0:
            return []

        where = _build_where_filter(
            document_type=document_type,
            document_id=document_id,
            document_ids=unique_doc_ids,
            section=section,
        )
        n_results = min(top_k, total_count)
        raw = self._collection.query(
            query_embeddings=[validated_query],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )

        ids = (raw.get("ids") or [[]])[0]
        documents = (raw.get("documents") or [[]])[0]
        metadatas = (raw.get("metadatas") or [[]])[0]
        distances = (raw.get("distances") or [[]])[0]

        matches: list[VectorSearchResult] = []
        for chunk_id, doc_text, meta, dist in zip(
            ids, documents, metadatas, distances
        ):
            distance_val = float(dist)
            similarity = max(0.0, min(1.0, 1.0 - distance_val))
            matches.append(
                VectorSearchResult(
                    chunk_id=chunk_id,
                    document_id=str(meta["document_id"]),
                    document_type=meta["document_type"],  # type: ignore[arg-type]
                    section=str(meta["section"]),
                    chunk_index=int(meta["chunk_index"]),
                    text=str(doc_text),
                    distance=distance_val,
                    score=round(similarity, 6),
                )
            )
        return matches

    def count(self) -> int:
        """Return total number of stored chunks in the collection."""
        return self._collection.count()
