"""Deterministic, explainable Resume-JD matching scoring engine."""

from __future__ import annotations

from collections.abc import Iterable
import math
import re

from fastapi import status

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.matching.skill_normalizer import (
    build_jd_skill_requirements,
    collect_candidate_skills,
    match_skill,
)
from backend.models.job_description import JobDescription
from backend.models.matching import (
    CandidateMatchScore,
    CandidateSkillEvidence,
    DimensionName,
    DimensionScore,
    EducationComparison,
    ExperienceComparison,
    ResponsibilityEvidence,
    RetrievalEvidenceExcerpt,
    RetrievalRelevanceDetail,
    SkillMatchDetail,
)
from backend.models.rag import CandidateSearchResult
from backend.models.resume import Resume

_EXCERPT_MAX_CHARS = 180
_EMAIL_RE = re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b")
_PHONE_RE = re.compile(
    r"(?:\(\+?91\)|\+?91[\s.-]?)?[6-9]\d{4}[\s.-]?\d{5}\b"
    r"|(?<!\w)\+?\d[\d\s().-]{7,}\d(?!\w)"
)
_URL_RE = re.compile(r"https?://\S+|www\.\S+", re.IGNORECASE)
_WIN_PATH_RE = re.compile(r"\b[A-Za-z]:\\(?:[^\s\\]+\\)*[^\s\\]*")
_POSIX_PATH_RE = re.compile(r"(?<!\w)/(?:[A-Za-z0-9._-]+/)+[A-Za-z0-9._-]+")
_JD_DERIVED_DIMENSIONS: tuple[DimensionName, ...] = (
    "required_skills",
    "preferred_skills",
    "experience",
    "education",
    "responsibilities_qualifications",
)

DEFAULT_WEIGHTS: dict[DimensionName, float] = {
    "required_skills": 0.35,
    "preferred_skills": 0.15,
    "experience": 0.20,
    "education": 0.10,
    "retrieval_relevance": 0.15,
    "responsibilities_qualifications": 0.05,
}

# Conservative degree-tier mapping (never infers unreported degrees or scores prestige/grades).
_DEGREE_TIER_PATTERNS: tuple[tuple[int, str, re.Pattern[str]], ...] = (
    (4, "phd", re.compile(r"\b(?:ph\.?\s*d\.?|doctorate|doctoral)\b", re.IGNORECASE)),
    (
        3,
        "masters",
        re.compile(
            r"\b(?:master'?s?|m\.?\s*tech\.?|mtech|m\.?\s*sc\.?|msc|m\.?\s*e\.?|m\.?\s*s\.?|mca|mba|post\s*graduate|postgraduate)\b",
            re.IGNORECASE,
        ),
    ),
    (
        2,
        "bachelors",
        re.compile(
            r"\b(?:bachelor'?s?|b\.?\s*tech\.?|btech|b\.?\s*sc\.?|bsc|b\.?\s*e\.?|b\.?\s*s\.?|bca|b\.?\s*com\.?|bba|under\s*graduate|undergraduate)\b",
            re.IGNORECASE,
        ),
    ),
    (
        1,
        "diploma",
        re.compile(r"\b(?:diploma|associate'?s?)\b", re.IGNORECASE),
    ),
    (
        0,
        "high_school",
        re.compile(r"\b(?:high\s+school|secondary|ssc|hsc|12th|10th)\b", re.IGNORECASE),
    ),
)

_TIER_TO_LABEL: dict[int, str] = {
    0: "high_school",
    1: "diploma",
    2: "bachelors",
    3: "masters",
    4: "phd",
}

_EDUCATION_FIELDS: tuple[str, ...] = (
    "computer science",
    "software engineering",
    "information technology",
    "computer engineering",
    "data science",
    "artificial intelligence",
    "machine learning",
    "electronics",
    "electrical engineering",
    "mathematics",
    "statistics",
    "physics",
    "cybersecurity",
    "engineering",
)

_RESP_STOPWORDS: frozenset[str] = frozenset(
    {
        "a",
        "an",
        "and",
        "are",
        "as",
        "at",
        "be",
        "by",
        "for",
        "from",
        "in",
        "into",
        "is",
        "of",
        "on",
        "or",
        "our",
        "that",
        "the",
        "to",
        "will",
        "with",
        "you",
        "your",
    }
)


def _clamp01(value: float) -> float:
    return max(0.0, min(1.0, value))


def _is_valid_non_negative_years(value: float | None) -> bool:
    if value is None or isinstance(value, bool):
        return False
    return math.isfinite(value) and 0.0 <= float(value) <= 80.0


def _validate_weights(
    weights: dict[DimensionName, float] | None,
) -> dict[DimensionName, float]:
    """Validate custom scoring weights strictly against all six supported dimensions."""
    if weights is None:
        return dict(DEFAULT_WEIGHTS)
    if not isinstance(weights, dict):
        raise AppException(
            message="Scoring weights must be a dictionary mapping dimensions to numbers.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_scoring_weights",
        )

    expected_keys = set(DEFAULT_WEIGHTS.keys())
    provided_keys = set(weights.keys())
    missing = sorted(expected_keys - provided_keys)
    extra = sorted(str(k) for k in (provided_keys - expected_keys))
    if missing or extra:
        raise AppException(
            message=(
                "Scoring weights must include exactly all six supported dimensions."
            ),
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_scoring_weights",
        )

    validated: dict[DimensionName, float] = {}
    for key, val in weights.items():
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise AppException(
                message=f"Weight for '{key}' must be a finite non-negative number.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_scoring_weights",
            )
        try:
            fval = float(val)
        except OverflowError as exc:
            raise AppException(
                message=f"Weight for '{key}' overflows finite float range.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_scoring_weights",
            ) from exc
        if not math.isfinite(fval) or fval < 0.0:
            raise AppException(
                message=f"Weight for '{key}' must be a finite non-negative number.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="invalid_scoring_weights",
            )
        validated[key] = fval

    try:
        total_weight = math.fsum(validated.values())
    except OverflowError as exc:
        raise AppException(
            message="Total scoring weight overflows finite float range.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_scoring_weights",
        ) from exc

    if not math.isfinite(total_weight) or total_weight <= 0.0:
        raise AppException(
            message="At least one scoring weight must be greater than zero and finite in total.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_scoring_weights",
        )
    return validated


def _validate_retrieval_identity(
    resume: Resume,
    retrieval_result: CandidateSearchResult | None,
) -> None:
    """Verify retrieval_result and all its evidence chunks belong to the supplied resume."""
    if retrieval_result is None:
        return
    if not resume.resume_id or not resume.resume_id.strip():
        raise AppException(
            message="resume.resume_id is required when a retrieval_result is provided.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="missing_resume_id",
        )
    if retrieval_result.resume_id != resume.resume_id:
        raise AppException(
            message="Retrieval result does not belong to the supplied candidate resume.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="retrieval_candidate_mismatch",
        )
    for chunk in retrieval_result.evidence:
        if chunk.document_type != "resume" or chunk.document_id != resume.resume_id:
            raise AppException(
                message="Retrieval evidence chunk does not belong to the supplied candidate resume.",
                status_code=status.HTTP_400_BAD_REQUEST,
                code="retrieval_candidate_mismatch",
            )


def _collect_redaction_terms(resume: Resume) -> list[str]:
    """Gather known identifying strings from structured Resume fields for excerpt sanitization."""
    terms: list[str] = []
    for raw in (resume.full_name, resume.email, resume.phone):
        if raw and raw.strip():
            terms.append(raw.strip())
    for exp in resume.work_experience:
        if exp.company and exp.company.strip():
            terms.append(exp.company.strip())
    for edu in resume.education:
        if edu.institution and edu.institution.strip():
            terms.append(edu.institution.strip())
    # Replace longer terms first so partial names do not break full-name redaction.
    return sorted(set(terms), key=len, reverse=True)


def _sanitize_excerpt(
    text: str,
    redact_terms: Iterable[str] = (),
    max_chars: int = _EXCERPT_MAX_CHARS,
) -> str:
    """Conservatively sanitize and bound an evidence excerpt for explainability output.

    Limitation: Heuristic regex and known-term redaction reduces exposure of contact
    details, employer/institution names, URLs, and paths, but cannot guarantee complete
    anonymization of unstructured free text.
    """
    cleaned = re.sub(r"\s+", " ", text).strip()
    cleaned = _EMAIL_RE.sub("[REDACTED_EMAIL]", cleaned)
    cleaned = _URL_RE.sub("[REDACTED_URL]", cleaned)
    cleaned = _WIN_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _POSIX_PATH_RE.sub("[REDACTED_PATH]", cleaned)
    cleaned = _PHONE_RE.sub("[REDACTED_PHONE]", cleaned)

    for term in redact_terms:
        if len(term) >= 2:
            cleaned = re.sub(
                rf"(?<!\w){re.escape(term)}(?!\w)",
                "[REDACTED]",
                cleaned,
                flags=re.IGNORECASE,
            )

    if len(cleaned) > max_chars:
        cleaned = cleaned[: max(1, max_chars - 3)].rstrip() + "..."
    return cleaned


def _score_skill_dimension(
    requested_skills: list[str],
    candidate_skills: dict[str, CandidateSkillEvidence],
    label: str,
) -> tuple[str, float | None, list[SkillMatchDetail], list[str], list[str]]:
    """Score either required or preferred skill requirements deterministically."""
    if not requested_skills:
        return "not_applicable", None, [], [], [f"No {label} specified in job description."]

    if not candidate_skills:
        return (
            "insufficient_evidence",
            None,
            [],
            list(requested_skills),
            [f"Candidate resume provides no usable skill evidence for {label}."],
        )

    matched: list[SkillMatchDetail] = []
    unmatched: list[str] = []
    total = 0.0

    for req in requested_skills:
        detail = match_skill(req, candidate_skills)
        total += detail.score
        if detail.match_type != "none":
            matched.append(detail)
        else:
            unmatched.append(req)

    raw_score = round(_clamp01(total / len(requested_skills)), 6)
    explanations = [
        f"Matched {len(matched)} of {len(requested_skills)} {label} "
        f"(raw score {raw_score:.4f})."
    ]
    if unmatched:
        explanations.append(f"Unmatched {label}: {', '.join(unmatched)}.")
    return "scored", raw_score, matched, unmatched, explanations


def _score_experience(
    jd: JobDescription,
    resume: Resume,
) -> tuple[ExperienceComparison, float | None]:
    """Compare validated numeric experience years without inferring from dates or titles.

    Formula:
    - Required only: 1.0 if cand >= req else cand / req (1.0 when req == 0).
    - Preferred only: 1.0 if cand >= pref else cand / pref (1.0 when pref == 0).
    - Both required and preferred (with pref > req):
      - cand >= pref -> 1.0
      - req <= cand < pref -> 0.85 + 0.15 * ((cand - req) / (pref - req))
      - cand < req -> 0.85 * (cand / req)
    """
    req_raw = jd.required_experience
    pref_raw = jd.preferred_experience
    cand_raw = resume.total_experience_years

    req = float(req_raw) if _is_valid_non_negative_years(req_raw) else None
    pref = float(pref_raw) if _is_valid_non_negative_years(pref_raw) else None
    cand = float(cand_raw) if _is_valid_non_negative_years(cand_raw) else None

    if req is None and pref is None:
        return (
            ExperienceComparison(
                required_years=None,
                preferred_years=None,
                candidate_years=cand,
                status="not_applicable",
                explanation="Job description does not specify numeric experience requirements.",
            ),
            None,
        )

    if cand is None:
        return (
            ExperienceComparison(
                required_years=req,
                preferred_years=pref,
                candidate_years=None,
                status="insufficient_evidence",
                explanation=(
                    "Candidate resume does not report numeric total experience years; "
                    "experience is not inferred from dates or job titles."
                ),
            ),
            None,
        )

    if req is not None and pref is not None and pref > req:
        if cand >= pref:
            score = 1.0
            msg = (
                f"Candidate reports {cand:g} year(s), meeting preferred requirement "
                f"of {pref:g} year(s) (required: {req:g})."
            )
        elif cand >= req:
            score = 0.85 + 0.15 * ((cand - req) / (pref - req))
            msg = (
                f"Candidate reports {cand:g} year(s), meeting required {req:g} year(s) "
                f"and partially meeting preferred {pref:g} year(s)."
            )
        else:
            score = 0.85 * (cand / req) if req > 0.0 else 0.85
            msg = (
                f"Candidate reports {cand:g} year(s), below required {req:g} year(s) "
                f"(preferred: {pref:g})."
            )
    else:
        target = req if req is not None else pref
        assert target is not None
        label = "required" if req is not None else "preferred"
        if target == 0.0 or cand >= target:
            score = 1.0
            msg = f"Candidate reports {cand:g} year(s), meeting {label} {target:g} year(s)."
        else:
            score = cand / target
            msg = f"Candidate reports {cand:g} year(s), below {label} {target:g} year(s)."

    clamped = round(_clamp01(score), 6)
    return (
        ExperienceComparison(
            required_years=req,
            preferred_years=pref,
            candidate_years=cand,
            status="scored",
            explanation=msg,
        ),
        clamped,
    )


def _parse_degree_tier(text: str | None) -> int | None:
    if not text or not text.strip():
        return None
    for tier, _, pattern in _DEGREE_TIER_PATTERNS:
        if pattern.search(text):
            return tier
    return None


def _extract_education_fields(text: str | None) -> set[str]:
    if not text or not text.strip():
        return set()
    lowered = text.lower()
    matched: set[str] = set()
    for field_name in _EDUCATION_FIELDS:
        if re.search(rf"\b{re.escape(field_name)}\b", lowered):
            matched.add(field_name)
    return matched


def _score_education(
    jd: JobDescription,
    resume: Resume,
) -> tuple[EducationComparison, float | None]:
    """Compare degree tier and field of study independently (never institution or grades).

    Formula:
    - Omitted JD education_requirements -> 'not_applicable'.
    - Non-empty JD education_requirements with no parseable degree or recognized field
      -> 'unsupported_requirement' (kept in denominator, never silently renormalized away).
    - When JD requests degree AND field: degree weight = 0.7, field weight = 0.3.
    - When JD requests degree only: degree weight = 1.0.
    - When JD requests field only: field weight = 1.0.
    - Missing candidate evidence for a requested component receives 0.0 contribution and
      status 'insufficient_evidence' (it is never silently dropped to grant full credit).
    - If ALL requested components lack candidate evidence -> dimension 'insufficient_evidence'.
    """
    jd_reqs = [req.strip() for req in jd.education_requirements if req and req.strip()]
    if not jd_reqs:
        return (
            EducationComparison(
                jd_requirements=[],
                status="not_applicable",
                explanation="Job description does not specify education requirements.",
            ),
            None,
        )

    req_tiers = [t for r in jd_reqs if (t := _parse_degree_tier(r)) is not None]
    req_fields: set[str] = set()
    for req in jd_reqs:
        req_fields.update(_extract_education_fields(req))

    if not req_tiers and not req_fields:
        return (
            EducationComparison(
                jd_requirements=jd_reqs,
                degree_status="unsupported_requirement",
                field_status="unsupported_requirement",
                status="unsupported_requirement",
                explanation=(
                    "Job description specifies education requirements that could not be "
                    "parsed into a supported degree level or recognized field of study."
                ),
            ),
            None,
        )

    # Collect ONLY degree and field_of_study — never institution, grade, or dates.
    cand_tiers: list[int] = []
    cand_fields: set[str] = set()
    for edu in resume.education:
        parsed_tier = _parse_degree_tier(edu.degree)
        if parsed_tier is not None:
            cand_tiers.append(parsed_tier)
        if edu.field_of_study:
            cand_fields.update(_extract_education_fields(edu.field_of_study))
        if edu.degree:
            cand_fields.update(_extract_education_fields(edu.degree))

    min_req_tier = min(req_tiers) if req_tiers else None
    max_cand_tier = max(cand_tiers) if cand_tiers else None
    matched_fields = sorted(req_fields & cand_fields)

    degree_status: str = "not_applicable"
    degree_score: float | None = None
    if min_req_tier is not None:
        if max_cand_tier is None:
            degree_status = "insufficient_evidence"
            degree_score = None
        else:
            degree_status = "scored"
            if max_cand_tier >= min_req_tier:
                degree_score = 1.0
            elif max_cand_tier == min_req_tier - 1:
                degree_score = 0.5
            else:
                degree_score = 0.0

    field_status: str = "not_applicable"
    field_score: float | None = None
    if req_fields:
        if not cand_fields:
            field_status = "insufficient_evidence"
            field_score = None
        else:
            field_status = "scored"
            field_score = 1.0 if matched_fields else 0.0

    # If every JD-requested component lacks candidate evidence, mark dimension insufficient.
    requested_statuses = [
        st for st in (degree_status, field_status) if st != "not_applicable"
    ]
    if all(st == "insufficient_evidence" for st in requested_statuses):
        return (
            EducationComparison(
                jd_requirements=jd_reqs,
                required_degree_level=_TIER_TO_LABEL[min_req_tier] if min_req_tier is not None else None,
                candidate_highest_degree_level=_TIER_TO_LABEL[max_cand_tier] if max_cand_tier is not None else None,
                degree_status=degree_status,  # type: ignore[arg-type]
                degree_score=degree_score,
                field_status=field_status,  # type: ignore[arg-type]
                field_score=field_score,
                matched_fields=matched_fields,
                status="insufficient_evidence",
                explanation=(
                    "Candidate resume lacks sufficient degree/field evidence for the "
                    "JD education requirement(s). (Institution names and grades are excluded.)"
                ),
            ),
            None,
        )

    # Compute weighted score and component-level evidence coverage across ALL
    # JD-requested components; missing requested components contribute 0.0 rather
    # than disappearing and inflating the score or coverage.
    if min_req_tier is not None and req_fields:
        raw_score = 0.7 * (degree_score or 0.0) + 0.3 * (field_score or 0.0)
        edu_coverage = (
            (0.7 if degree_status == "scored" else 0.0)
            + (0.3 if field_status == "scored" else 0.0)
        )
    elif min_req_tier is not None:
        raw_score = degree_score or 0.0
        edu_coverage = 1.0 if degree_status == "scored" else 0.0
    else:
        raw_score = field_score or 0.0
        edu_coverage = 1.0 if field_status == "scored" else 0.0

    clamped = round(_clamp01(raw_score), 6)
    clamped_coverage = round(_clamp01(edu_coverage), 6)
    parts: list[str] = []
    if min_req_tier is not None:
        if max_cand_tier is not None:
            parts.append(
                f"Degree component: '{_TIER_TO_LABEL[max_cand_tier]}' vs required "
                f"'{_TIER_TO_LABEL[min_req_tier]}' (score {degree_score:.2f})."
            )
        else:
            parts.append(
                f"Degree component: insufficient candidate evidence for required "
                f"'{_TIER_TO_LABEL[min_req_tier]}' (contributes 0.00)."
            )
    if req_fields:
        if cand_fields:
            if matched_fields:
                parts.append(
                    f"Field component: matched {', '.join(matched_fields)} (score 1.00)."
                )
            else:
                parts.append(
                    "Field component: candidate field did not match JD requirement(s) (score 0.00)."
                )
        else:
            parts.append(
                "Field component: insufficient candidate evidence for JD field "
                "requirement(s) (contributes 0.00)."
            )

    return (
        EducationComparison(
            jd_requirements=jd_reqs,
            required_degree_level=_TIER_TO_LABEL[min_req_tier] if min_req_tier is not None else None,
            candidate_highest_degree_level=_TIER_TO_LABEL[max_cand_tier] if max_cand_tier is not None else None,
            degree_status=degree_status,  # type: ignore[arg-type]
            degree_score=degree_score,
            field_status=field_status,  # type: ignore[arg-type]
            field_score=field_score,
            matched_fields=matched_fields,
            evidence_coverage=clamped_coverage,
            status="scored",
            explanation=" ".join(parts) + " (Institution names and grades are excluded.)",
        ),
        clamped,
    )


def compute_max_theoretical_rrf_score(settings: Settings) -> float:
    """Compute the theoretical ceiling for CandidateSearchResult.hybrid_score."""
    base = (settings.hybrid_semantic_weight + settings.hybrid_bm25_weight) / (
        settings.rrf_k + 1
    )
    corroboration_multiplier = 1.0 + 0.25 * min(2, settings.max_evidence_per_candidate - 1)
    return base * corroboration_multiplier


def _score_retrieval_relevance(
    retrieval_result: CandidateSearchResult | None,
    settings: Settings,
    redact_terms: list[str],
) -> tuple[RetrievalRelevanceDetail, float | None, list[str]]:
    """Normalize existing CandidateSearchResult.hybrid_score against theoretical RRF max."""
    max_score = compute_max_theoretical_rrf_score(settings)
    if retrieval_result is None:
        return (
            RetrievalRelevanceDetail(
                status="insufficient_evidence",
                max_theoretical_score=round(max_score, 8),
            ),
            None,
            ["No hybrid retrieval result was provided for this candidate."],
        )

    raw_hybrid = max(0.0, float(retrieval_result.hybrid_score))
    normalized = round(_clamp01(raw_hybrid / max_score), 6) if max_score > 0.0 else 0.0
    matching_sections = sorted({chunk.section for chunk in retrieval_result.evidence})
    sources = list(retrieval_result.retrieval_sources)

    excerpts = [
        RetrievalEvidenceExcerpt(
            chunk_id=chunk.chunk_id,
            section=chunk.section,
            chunk_index=chunk.chunk_index,
            rrf_score=chunk.rrf_score,
            semantic_rank=chunk.semantic_rank,
            bm25_rank=chunk.bm25_rank,
            excerpt=_sanitize_excerpt(chunk.text, redact_terms=redact_terms),
        )
        for chunk in retrieval_result.evidence
    ]

    explanations = [
        f"Normalized hybrid retrieval relevance {normalized:.4f} "
        f"(raw RRF score {raw_hybrid:.6f} / theoretical ceiling {max_score:.6f}; "
        "not a probability).",
        f"Retrieval sources: {', '.join(sources) if sources else 'none'}.",
    ]
    if matching_sections:
        explanations.append(f"Matching section(s): {', '.join(matching_sections)}.")

    return (
        RetrievalRelevanceDetail(
            status="scored",
            retrieval_sources=sources,
            raw_hybrid_score=round(raw_hybrid, 8),
            max_theoretical_score=round(max_score, 8),
            normalized_score=normalized,
            matched_chunk_count=retrieval_result.matched_chunk_count,
            matching_sections=matching_sections,
            evidence_excerpts=excerpts,
        ),
        normalized,
        explanations,
    )


def _normalize_phrase_tokens(text: str) -> tuple[str, list[str]]:
    lowered = text.lower()
    cleaned = re.sub(r"[^a-z0-9+#/.-]+", " ", lowered).strip()
    content_tokens = [
        tok
        for tok in cleaned.split()
        if len(tok) >= 3 and tok not in _RESP_STOPWORDS
    ]
    return f" {cleaned} ", content_tokens


def _score_responsibilities_qualifications(
    jd: JobDescription,
    resume: Resume,
    retrieval_result: CandidateSearchResult | None,
    redact_terms: list[str],
) -> tuple[str, float | None, list[ResponsibilityEvidence], list[str]]:
    """Compare JD responsibilities/qualifications with structured bullets (chunk fallback)."""
    jd_items: list[str] = []
    seen_jd: set[str] = set()
    for raw in (
        *jd.responsibilities,
        *jd.required_qualifications,
        *jd.preferred_qualifications,
    ):
        stripped = raw.strip()
        key = stripped.lower()
        if stripped and key not in seen_jd:
            seen_jd.add(key)
            jd_items.append(stripped)

    if not jd_items:
        return (
            "not_applicable",
            None,
            [],
            ["No responsibilities or qualifications specified in job description."],
        )

    # Prefer structured work-experience responsibilities and project descriptions.
    candidate_segments: list[tuple[str, str]] = []
    for exp in resume.work_experience:
        for resp in exp.responsibilities:
            if resp and resp.strip():
                candidate_segments.append(("resume.work_experience", resp.strip()))
    for proj in resume.projects:
        if proj.description and proj.description.strip():
            candidate_segments.append(("resume.projects", proj.description.strip()))

    # Fallback to retrieved evidence chunks only if structured text is absent.
    if not candidate_segments and retrieval_result is not None:
        for chunk in retrieval_result.evidence:
            for line in re.split(r"[\r\n]+", chunk.text):
                if line.strip():
                    candidate_segments.append(
                        (f"retrieval_chunk:{chunk.section}", line.strip())
                    )

    if not candidate_segments:
        return (
            "insufficient_evidence",
            None,
            [],
            ["Candidate provides no work-experience, project, or chunk text evidence."],
        )

    prepared_segments = [
        (src, text, *_normalize_phrase_tokens(text)) for src, text in candidate_segments
    ]

    evidences: list[ResponsibilityEvidence] = []
    total = 0.0

    for item in jd_items:
        item_norm, item_tokens = _normalize_phrase_tokens(item)
        item_token_set = list(dict.fromkeys(item_tokens))
        best_score = 0.0
        best_excerpt: str | None = None
        best_source: str | None = None

        for src, raw_seg, seg_norm, seg_tokens in prepared_segments:
            if item_norm.strip() and item_norm in seg_norm:
                score = 1.0
            elif item_token_set:
                seg_token_set = set(seg_tokens)
                recall = sum(1 for t in item_token_set if t in seg_token_set) / len(
                    item_token_set
                )
                if recall >= 0.70:
                    score = 0.75
                elif recall >= 0.50:
                    score = 0.5
                else:
                    score = 0.0
            else:
                score = 0.0

            if score > best_score:
                best_score = score
                best_excerpt = raw_seg
                best_source = src

        total += best_score
        evidences.append(
            ResponsibilityEvidence(
                jd_item=item,
                matched_excerpt=(
                    _sanitize_excerpt(best_excerpt, redact_terms=redact_terms)
                    if best_score > 0.0 and best_excerpt is not None
                    else None
                ),
                source=best_source if best_score > 0.0 else None,
                score=round(best_score, 6),
            )
        )

    raw_score = round(_clamp01(total / len(jd_items)), 6)
    matched_count = sum(1 for ev in evidences if ev.score > 0.0)
    explanation = (
        f"Matched {matched_count} of {len(jd_items)} responsibility/qualification "
        f"item(s) via conservative lexical overlap (raw score {raw_score:.4f})."
    )
    return "scored", raw_score, evidences, [explanation]


def score_candidate_match(
    resume: Resume,
    jd: JobDescription,
    retrieval_result: CandidateSearchResult | None = None,
    settings: Settings | None = None,
    weights: dict[DimensionName, float] | None = None,
) -> CandidateMatchScore:
    """Compute a deterministic, explainable 0-100 job-match score for one Resume-JD pair.

    Rules:
    - Dimensions omitted by the JD ('not_applicable') are excluded and the remaining
      active JD dimension weights are renormalized to sum to 1.0.
    - Candidate missing evidence ('insufficient_evidence') is NOT renormalized away;
      it contributes 0.0 and lowers evidence_coverage.
    - Never uses PII, employer names, institution names, grades, or inferred dates.
    """
    resolved_settings = settings or get_settings()
    configured_weights = _validate_weights(weights)
    _validate_retrieval_identity(resume, retrieval_result)
    redact_terms = _collect_redaction_terms(resume)

    candidate_skills = collect_candidate_skills(resume)
    req_skills, pref_skills = build_jd_skill_requirements(jd)

    req_status, req_raw, req_matched, req_unmatched, req_expl = _score_skill_dimension(
        req_skills, candidate_skills, "required skill(s)"
    )
    pref_status, pref_raw, pref_matched, pref_unmatched, pref_expl = _score_skill_dimension(
        pref_skills, candidate_skills, "preferred skill(s)"
    )
    exp_comp, exp_raw = _score_experience(jd, resume)
    edu_comp, edu_raw = _score_education(jd, resume)
    ret_detail, ret_raw, ret_expl = _score_retrieval_relevance(
        retrieval_result, resolved_settings, redact_terms
    )
    resp_status, resp_raw, resp_evidences, resp_expl = (
        _score_responsibilities_qualifications(
            jd, resume, retrieval_result, redact_terms
        )
    )

    dim_inputs: dict[DimensionName, tuple[str, float | None, list[str]]] = {
        "required_skills": (req_status, req_raw, req_expl),
        "preferred_skills": (pref_status, pref_raw, pref_expl),
        "experience": (exp_comp.status, exp_raw, [exp_comp.explanation]),
        "education": (edu_comp.status, edu_raw, [edu_comp.explanation]),
        "retrieval_relevance": (ret_detail.status, ret_raw, ret_expl),
        "responsibilities_qualifications": (resp_status, resp_raw, resp_expl),
    }

    # Reject JDs that contain no evaluable JD-derived requirement at all.
    has_evaluable_jd_dim = any(
        dim_inputs[name][0] not in {"not_applicable", "unsupported_requirement"}
        for name in _JD_DERIVED_DIMENSIONS
    )
    if not has_evaluable_jd_dim:
        raise AppException(
            message=(
                "Job description contains no evaluable scoring dimensions; "
                "cannot produce a candidate match score."
            ),
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            code="unscorable_job_description",
        )

    missing_jd_dimensions: list[DimensionName] = [
        name for name, (dim_status, _, _) in dim_inputs.items() if dim_status == "not_applicable"
    ]
    try:
        active_weight_sum = math.fsum(
            configured_weights[name]
            for name, (dim_status, _, _) in dim_inputs.items()
            if dim_status != "not_applicable"
        )
    except OverflowError as exc:
        raise AppException(
            message="Active scoring weight total overflows finite float range.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_scoring_weights",
        ) from exc
    if not math.isfinite(active_weight_sum) or active_weight_sum <= 0.0:
        raise AppException(
            message="Active scoring dimensions have zero or non-finite total configured weight.",
            status_code=status.HTTP_400_BAD_REQUEST,
            code="invalid_scoring_weights",
        )

    effective_weights: dict[DimensionName, float] = {}
    dimensions: dict[DimensionName, DimensionScore] = {}
    evidence_coverage = 0.0
    total_weighted = 0.0
    explanation_reasons: list[str] = []

    for name, (dim_status, raw_score, expl) in dim_inputs.items():
        cfg_w = configured_weights[name]
        if dim_status == "not_applicable" or active_weight_sum <= 0.0:
            eff_w = 0.0
        else:
            eff_w = cfg_w / active_weight_sum

        effective_weights[name] = round(eff_w, 6)

        if dim_status == "scored" and raw_score is not None:
            contribution = round(100.0 * eff_w * raw_score, 4)
            if name == "education":
                evidence_coverage += eff_w * edu_comp.evidence_coverage
            else:
                evidence_coverage += eff_w
            total_weighted += 100.0 * eff_w * raw_score
        else:
            contribution = 0.0

        dimensions[name] = DimensionScore(
            dimension=name,
            status=dim_status,  # type: ignore[arg-type]
            raw_score=raw_score,
            configured_weight=cfg_w,
            effective_weight=round(eff_w, 6),
            weighted_contribution=contribution,
            explanation=expl,
        )

        if dim_status == "scored" and expl:
            explanation_reasons.append(f"{name}: {expl[0]}")
        elif dim_status == "insufficient_evidence":
            explanation_reasons.append(f"{name}: insufficient candidate evidence.")
        elif dim_status == "unsupported_requirement":
            explanation_reasons.append(f"{name}: unsupported JD requirement.")

    overall_score = round(max(0.0, min(100.0, total_weighted)), 2)
    bounded_coverage = round(_clamp01(evidence_coverage), 4)

    return CandidateMatchScore(
        resume_id=resume.resume_id,
        job_description_id=jd.job_description_id,
        overall_score=overall_score,
        evidence_coverage=bounded_coverage,
        configured_weights=dict(configured_weights),
        effective_weights=effective_weights,
        missing_jd_dimensions=missing_jd_dimensions,
        dimensions=dimensions,
        matched_required_skills=req_matched,
        unmatched_required_skills=req_unmatched,
        matched_preferred_skills=pref_matched,
        unmatched_preferred_skills=pref_unmatched,
        experience_comparison=exp_comp,
        education_comparison=edu_comp,
        retrieval_relevance=ret_detail,
        responsibility_evidence=resp_evidences,
        explanation_reasons=explanation_reasons,
    )
