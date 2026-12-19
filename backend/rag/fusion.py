"""Reciprocal Rank Fusion (RRF) and candidate-level ranking aggregation."""

from collections import defaultdict
from typing import Literal

from backend.models.rag import (
    BM25SearchResult,
    CandidateSearchResult,
    HybridChunkResult,
    VectorSearchResult,
)


def fuse_results_rrf(
    semantic_results: list[VectorSearchResult],
    bm25_results: list[BM25SearchResult],
    rrf_k: int = 60,
    semantic_weight: float = 1.0,
    bm25_weight: float = 1.0,
) -> list[HybridChunkResult]:
    """Merge semantic and BM25 chunk rankings using Reciprocal Rank Fusion."""
    merged: dict[str, dict[str, object]] = {}

    for rank, item in enumerate(semantic_results, start=1):
        if item.chunk_id not in merged:
            merged[item.chunk_id] = {
                "chunk_id": item.chunk_id,
                "document_id": item.document_id,
                "document_type": item.document_type,
                "section": item.section,
                "chunk_index": item.chunk_index,
                "text": item.text,
                "semantic_rank": rank,
                "semantic_score": item.score,
                "bm25_rank": None,
                "bm25_score": None,
            }

    for rank, item in enumerate(bm25_results, start=1):
        entry = merged.get(item.chunk_id)
        if entry is None:
            merged[item.chunk_id] = {
                "chunk_id": item.chunk_id,
                "document_id": item.document_id,
                "document_type": item.document_type,
                "section": item.section,
                "chunk_index": item.chunk_index,
                "text": item.text,
                "semantic_rank": None,
                "semantic_score": None,
                "bm25_rank": rank,
                "bm25_score": item.bm25_score,
            }
        elif entry["bm25_rank"] is None:
            entry["bm25_rank"] = rank
            entry["bm25_score"] = item.bm25_score

    fused: list[HybridChunkResult] = []
    for entry in merged.values():
        sem_rank = entry["semantic_rank"]
        bm_rank = entry["bm25_rank"]
        rrf_score = 0.0
        if isinstance(sem_rank, int):
            rrf_score += semantic_weight / (rrf_k + sem_rank)
        if isinstance(bm_rank, int):
            rrf_score += bm25_weight / (rrf_k + bm_rank)

        fused.append(
            HybridChunkResult(
                chunk_id=str(entry["chunk_id"]),
                document_id=str(entry["document_id"]),
                document_type=entry["document_type"],  # type: ignore[arg-type]
                section=str(entry["section"]),
                chunk_index=int(entry["chunk_index"]),  # type: ignore[arg-type]
                text=str(entry["text"]),
                rrf_score=round(rrf_score, 8),
                semantic_rank=sem_rank if isinstance(sem_rank, int) else None,
                bm25_rank=bm_rank if isinstance(bm_rank, int) else None,
                semantic_score=(
                    float(entry["semantic_score"])
                    if entry["semantic_score"] is not None
                    else None
                ),
                bm25_score=(
                    float(entry["bm25_score"])
                    if entry["bm25_score"] is not None
                    else None
                ),
            )
        )

    fused.sort(key=lambda item: (-item.rrf_score, item.chunk_id))
    return fused


def _select_diverse_evidence(
    chunks: list[HybridChunkResult],
    max_evidence: int,
) -> list[HybridChunkResult]:
    """Select top evidence chunks prioritizing distinct resume sections."""
    if max_evidence <= 0 or not chunks:
        return []

    ordered = sorted(
        chunks, key=lambda c: (-c.rrf_score, c.chunk_index, c.chunk_id)
    )
    selected: list[HybridChunkResult] = []
    selected_ids: set[str] = set()
    seen_sections: set[str] = set()

    # First pass: pick highest-scoring chunk from each distinct section
    for chunk in ordered:
        if len(selected) >= max_evidence:
            break
        if chunk.section not in seen_sections:
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)
            seen_sections.add(chunk.section)

    # Second pass: fill remaining slots with next highest-scoring chunks
    for chunk in ordered:
        if len(selected) >= max_evidence:
            break
        if chunk.chunk_id not in selected_ids:
            selected.append(chunk)
            selected_ids.add(chunk.chunk_id)

    selected.sort(key=lambda c: (-c.rrf_score, c.chunk_index, c.chunk_id))
    return selected


def aggregate_candidates(
    fused_chunks: list[HybridChunkResult],
    top_k: int = 5,
    max_evidence: int = 3,
) -> list[CandidateSearchResult]:
    """Group fused chunks by resume_id and compute candidate-level hybrid scores."""
    if top_k <= 0 or not fused_chunks:
        return []

    grouped: dict[str, list[HybridChunkResult]] = defaultdict(list)
    for chunk in fused_chunks:
        grouped[chunk.document_id].append(chunk)

    candidates: list[CandidateSearchResult] = []
    for resume_id, chunks in grouped.items():
        evidence = _select_diverse_evidence(chunks, max_evidence=max_evidence)
        if not evidence:
            continue

        best_score = evidence[0].rrf_score
        corroboration = sum(chunk.rrf_score for chunk in evidence[1:3])
        hybrid_score = round(best_score + 0.25 * corroboration, 8)

        sources: list[Literal["semantic", "bm25"]] = []
        if any(c.semantic_rank is not None for c in chunks):
            sources.append("semantic")
        if any(c.bm25_rank is not None for c in chunks):
            sources.append("bm25")

        reasons: list[str] = []
        if "semantic" in sources:
            reasons.append("Retrieved through semantic search.")
        if "bm25" in sources:
            reasons.append("Retrieved through BM25.")
        distinct_sections = {c.section for c in evidence}
        if len(distinct_sections) > 1:
            reasons.append(
                f"Evidence found across {len(distinct_sections)} resume sections."
            )
        reasons.append(
            f"{len(evidence)} evidence chunk(s) selected from {len(chunks)} fused pool match(es)."
        )

        candidates.append(
            CandidateSearchResult(
                resume_id=resume_id,
                hybrid_score=hybrid_score,
                retrieval_sources=sources,
                matched_chunk_count=len(chunks),
                evidence=evidence,
                ranking_reasons=reasons,
            )
        )

    candidates.sort(key=lambda c: (-c.hybrid_score, c.resume_id))
    return candidates[:top_k]
