"""Orchestration service for matching anonymized resumes against an extracted JD."""

from __future__ import annotations

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.matching.scoring_service import score_candidate_match
from backend.models.job_description import JobDescription
from backend.models.matching import (
    CandidateMatchScore,
    MatchJobDescriptionRequest,
    MatchJobDescriptionResponse,
    SkippedCandidate,
)
from backend.models.resume import Resume
from backend.rag.bm25_store import BM25Store
from backend.rag.embeddings import EmbeddingProvider
from backend.rag.retrieval_service import hybrid_search_resumes
from backend.rag.vector_store import ChromaVectorStore
from backend.services.anonymized_storage_service import validate_resume_id
from backend.services.jd_storage_service import get_job_description, validate_jd_id
from backend.services.resume_extraction_service import (
    ResumeExtractionProvider,
    extract_structured_resume_by_id,
)

logger = get_logger(__name__)

_SKIPPABLE_RESUME_ERRORS: dict[str, str] = {
    "processed_resume_not_found": "Structured resume artifact was not found.",
    "artifact_not_found": "Anonymized resume artifact was not found.",
    "corrupted_processed_resume": "Structured resume artifact is unreadable or malformed.",
    "corrupted_artifact": "Anonymized resume artifact is unreadable or malformed.",
    "artifact_read_error": "Resume artifact could not be read.",
    "resume_storage_error": "Structured resume artifact could not be persisted.",
    "processed_resume_already_exists": (
        "Structured resume artifact creation conflicted with a concurrent request."
    ),
    "empty_input": "Anonymized resume artifact contains no usable text.",
    "invalid_extraction_output": "Structured resume extraction returned invalid output.",
    "empty_llm_output": "Structured resume extraction returned empty output.",
    "llm_provider_error": "Hosted LLM provider failed during resume extraction.",
    "llm_provider_unconfigured": (
        "Hosted LLM provider is not configured for resume extraction."
    ),
}

_LLM_PROVIDER_ERROR_CODES: frozenset[str] = frozenset(
    {"llm_provider_error", "llm_provider_unconfigured"}
)


def _dedupe_non_empty(values: list[str]) -> list[str]:
    """Strip, drop blanks, and deduplicate strings case-insensitively."""
    result: list[str] = []
    seen: set[str] = set()
    for raw in values:
        cleaned = raw.strip()
        if not cleaned:
            continue
        key = cleaned.lower()
        if key not in seen:
            seen.add(key)
            result.append(cleaned)
    return result


def build_structured_jd_query(jd: JobDescription) -> str:
    """Build a high-signal retrieval query exclusively from safe structured JD fields.

    Intentionally excludes ``company_name``, ``processed_text``, ``summary``, benefits,
    and boilerplate footer text to maximize retrieval precision and privacy.
    """
    sections: list[str] = []

    if jd.job_title and jd.job_title.strip():
        sections.append(f"Job Title: {jd.job_title.strip()}")

    labeled_lists: tuple[tuple[str, list[str]], ...] = (
        ("Required Skills", jd.required_skills),
        ("Technical Skills", jd.technical_skills),
        ("Preferred Skills", jd.preferred_skills),
        ("Education Requirements", jd.education_requirements),
        ("Required Qualifications", jd.required_qualifications),
        ("Preferred Qualifications", jd.preferred_qualifications),
        ("Responsibilities", jd.responsibilities),
        ("Soft Skills", jd.soft_skills),
    )
    for label, values in labeled_lists:
        items = _dedupe_non_empty(values)
        if items:
            sections.append(f"{label}: {', '.join(items)}")

    if sections:
        return "\n".join(sections)

    exp_years = (
        jd.required_experience
        if jd.required_experience is not None
        else jd.preferred_experience
    )
    if exp_years is not None:
        return f"Experience: {exp_years:g} years experience"

    raise AppException(
        message=(
            "Job description contains no usable structured fields for retrieval; "
            "cannot match candidates."
        ),
        status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
        code="unscorable_job_description",
    )


def _validate_and_dedupe_resume_ids(
    resume_ids: list[str] | None,
) -> list[str] | None:
    """Validate each resume UUID and deduplicate while preserving caller order."""
    if resume_ids is None:
        return None
    unique_ids: list[str] = []
    seen: set[str] = set()
    for raw_id in resume_ids:
        canonical = validate_resume_id(raw_id)
        if canonical not in seen:
            seen.add(canonical)
            unique_ids.append(canonical)
    return unique_ids


def _ensure_jd_is_scorable(jd: JobDescription, settings: Settings) -> None:
    """Verify the JD has at least one evaluable scoring dimension before external calls."""
    score_candidate_match(
        resume=Resume(resume_id=None),
        jd=jd,
        retrieval_result=None,
        settings=settings,
    )


def match_resumes_for_job_description(
    jd_id: str,
    request: MatchJobDescriptionRequest,
    settings: Settings | None = None,
    embedding_provider: EmbeddingProvider | None = None,
    vector_store: ChromaVectorStore | None = None,
    bm25_store: BM25Store | None = None,
    resume_extraction_provider: ResumeExtractionProvider | None = None,
) -> MatchJobDescriptionResponse:
    """Orchestrate hybrid retrieval, cache-first resume loading, and deterministic scoring."""
    resolved_settings = settings or get_settings()
    canonical_jd_id = validate_jd_id(jd_id)
    selected_resume_ids = _validate_and_dedupe_resume_ids(request.resume_ids)

    stored_jd = get_job_description(jd_id=canonical_jd_id, settings=resolved_settings)
    if stored_jd.extracted is None:
        raise AppException(
            message=(
                "Job description has not been extracted yet. "
                "Call POST /api/v1/job-descriptions/{jd_id}/extract before matching."
            ),
            status_code=status.HTTP_409_CONFLICT,
            code="job_description_not_extracted",
        )

    jd = stored_jd.extracted.model_copy(update={"job_description_id": canonical_jd_id})
    _ensure_jd_is_scorable(jd, resolved_settings)

    if selected_resume_ids is not None and not selected_resume_ids:
        logger.info(
            "Matching skipped for empty resume selection: jd_id=%s",
            canonical_jd_id,
        )
        return MatchJobDescriptionResponse(
            success=True,
            job_description_id=canonical_jd_id,
            result_count=0,
            retrieval_query_source="structured_jd",
            total_candidates_retrieved=0,
            results=[],
            skipped_candidates=[],
        )

    query_text = build_structured_jd_query(jd)
    retrieval_top_k = (
        max(request.top_k, len(selected_resume_ids))
        if selected_resume_ids is not None
        else request.top_k
    )
    retrieved_candidates = hybrid_search_resumes(
        query_text=query_text,
        top_k=retrieval_top_k,
        document_ids=selected_resume_ids,
        section=request.section,
        settings=resolved_settings,
        embedding_provider=embedding_provider,
        vector_store=vector_store,
        bm25_store=bm25_store,
    )
    retrieval_by_id = {candidate.resume_id: candidate for candidate in retrieved_candidates}

    candidate_ids = (
        selected_resume_ids
        if selected_resume_ids is not None
        else [candidate.resume_id for candidate in retrieved_candidates]
    )

    scored_results: list[CandidateMatchScore] = []
    skipped_candidates: list[SkippedCandidate] = []
    last_provider_exc: AppException | None = None

    for candidate_id in candidate_ids:
        try:
            resume = extract_structured_resume_by_id(
                resume_id=candidate_id,
                settings=resolved_settings,
                provider=resume_extraction_provider,
            )
        except AppException as exc:
            safe_reason = _SKIPPABLE_RESUME_ERRORS.get(exc.code)
            if safe_reason is None:
                raise
            if exc.code in _LLM_PROVIDER_ERROR_CODES:
                last_provider_exc = exc
            skipped_candidates.append(
                SkippedCandidate(
                    resume_id=candidate_id,
                    error_code=exc.code,
                    reason=safe_reason,
                )
            )
            logger.warning(
                "Skipped candidate during matching: jd_id=%s resume_id=%s error_code=%s",
                canonical_jd_id,
                candidate_id,
                exc.code,
            )
            continue

        match_score = score_candidate_match(
            resume=resume,
            jd=jd,
            retrieval_result=retrieval_by_id.get(candidate_id),
            settings=resolved_settings,
        )
        scored_results.append(match_score)

    if (
        not scored_results
        and skipped_candidates
        and last_provider_exc is not None
        and all(
            skipped.error_code in _LLM_PROVIDER_ERROR_CODES
            for skipped in skipped_candidates
        )
    ):
        raise AppException(
            message=_SKIPPABLE_RESUME_ERRORS[last_provider_exc.code],
            status_code=last_provider_exc.status_code,
            code=last_provider_exc.code,
        ) from last_provider_exc

    scored_results.sort(
        key=lambda item: (
            -item.overall_score,
            -item.evidence_coverage,
            item.resume_id or "",
        )
    )
    final_results = scored_results[: request.top_k]

    logger.info(
        "Matching completed: jd_id=%s selected=%s retrieved=%d scored=%d skipped=%d returned=%d",
        canonical_jd_id,
        len(selected_resume_ids) if selected_resume_ids is not None else "all",
        len(retrieved_candidates),
        len(scored_results),
        len(skipped_candidates),
        len(final_results),
    )

    return MatchJobDescriptionResponse(
        success=True,
        job_description_id=canonical_jd_id,
        result_count=len(final_results),
        retrieval_query_source="structured_jd",
        total_candidates_retrieved=len(retrieved_candidates),
        results=final_results,
        skipped_candidates=skipped_candidates,
    )
