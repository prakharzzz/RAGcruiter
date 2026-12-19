"""Pydantic schemas for deterministic, explainable Resume-JD matching scores."""

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator

DimensionName = Literal[
    "required_skills",
    "preferred_skills",
    "experience",
    "education",
    "retrieval_relevance",
    "responsibilities_qualifications",
]

DimensionStatus = Literal[
    "scored",
    "insufficient_evidence",
    "not_applicable",
    "unsupported_requirement",
]
SkillMatchType = Literal["exact", "alias", "partial", "related", "none"]
SkillProvenance = Literal[
    "resume.skills",
    "resume.work_experience",
    "resume.projects",
    "resume.certifications",
]


class CandidateSkillEvidence(BaseModel):
    """Deduplicated canonical skill collected from safe structured Resume fields."""

    model_config = ConfigDict(extra="forbid")

    canonical_skill: str
    raw_terms: list[str] = Field(default_factory=list)
    sources: list[SkillProvenance] = Field(default_factory=list)


class SkillMatchDetail(BaseModel):
    """Auditable match outcome for a single requested JD skill requirement."""

    model_config = ConfigDict(extra="forbid")

    requested_skill: str
    canonical_requested: str
    matched_skill: str | None = None
    canonical_matched: str | None = None
    match_type: SkillMatchType
    score: float = Field(..., ge=0.0, le=1.0)
    sources: list[SkillProvenance] = Field(default_factory=list)
    explanation: str


class ExperienceComparison(BaseModel):
    """Numeric experience comparison without inferring years from dates or titles."""

    model_config = ConfigDict(extra="forbid")

    required_years: float | None = Field(default=None, ge=0.0, le=80.0)
    preferred_years: float | None = Field(default=None, ge=0.0, le=80.0)
    candidate_years: float | None = Field(default=None, ge=0.0, le=80.0)
    status: DimensionStatus
    explanation: str


class EducationComparison(BaseModel):
    """Degree-tier and field-of-study comparison (never scores institution or grades)."""

    model_config = ConfigDict(extra="forbid")

    jd_requirements: list[str] = Field(default_factory=list)
    required_degree_level: str | None = None
    candidate_highest_degree_level: str | None = None
    degree_status: DimensionStatus = "not_applicable"
    degree_score: float | None = Field(default=None, ge=0.0, le=1.0)
    field_status: DimensionStatus = "not_applicable"
    field_score: float | None = Field(default=None, ge=0.0, le=1.0)
    matched_fields: list[str] = Field(default_factory=list)
    evidence_coverage: float = Field(default=0.0, ge=0.0, le=1.0)
    status: DimensionStatus
    explanation: str


class RetrievalEvidenceExcerpt(BaseModel):
    """Short, sanitized retrieval evidence excerpt (never returns full raw chunk text)."""

    model_config = ConfigDict(extra="forbid")

    chunk_id: str
    section: str
    chunk_index: int = Field(..., ge=0)
    rrf_score: float = Field(..., ge=0.0)
    semantic_rank: int | None = Field(default=None, ge=1)
    bm25_rank: int | None = Field(default=None, ge=1)
    excerpt: str


class RetrievalRelevanceDetail(BaseModel):
    """Normalized hybrid retrieval relevance derived from CandidateSearchResult."""

    model_config = ConfigDict(extra="forbid")

    status: DimensionStatus
    retrieval_sources: list[Literal["semantic", "bm25"]] = Field(default_factory=list)
    raw_hybrid_score: float | None = Field(default=None, ge=0.0)
    max_theoretical_score: float = Field(..., gt=0.0)
    normalized_score: float | None = Field(default=None, ge=0.0, le=1.0)
    matched_chunk_count: int = Field(default=0, ge=0)
    matching_sections: list[str] = Field(default_factory=list)
    evidence_excerpts: list[RetrievalEvidenceExcerpt] = Field(default_factory=list)


class ResponsibilityEvidence(BaseModel):
    """Lexical overlap evidence for a JD responsibility or qualification item."""

    model_config = ConfigDict(extra="forbid")

    jd_item: str
    matched_excerpt: str | None = None
    source: str | None = None
    score: float = Field(..., ge=0.0, le=1.0)


class DimensionScore(BaseModel):
    """Per-dimension score, configured/effective weight, contribution, and explanation."""

    model_config = ConfigDict(extra="forbid")

    dimension: DimensionName
    status: DimensionStatus
    raw_score: float | None = Field(default=None, ge=0.0, le=1.0)
    configured_weight: float = Field(..., ge=0.0)
    effective_weight: float = Field(..., ge=0.0, le=1.0)
    weighted_contribution: float = Field(..., ge=0.0, le=100.0)
    explanation: list[str] = Field(default_factory=list)


class CandidateMatchScore(BaseModel):
    """Deterministic, explainable Resume-JD job-match score (not a hiring probability)."""

    model_config = ConfigDict(extra="forbid")

    resume_id: str | None = None
    job_description_id: str | None = None
    overall_score: float = Field(..., ge=0.0, le=100.0)
    evidence_coverage: float = Field(..., ge=0.0, le=1.0)
    configured_weights: dict[DimensionName, float]
    effective_weights: dict[DimensionName, float]
    missing_jd_dimensions: list[DimensionName] = Field(default_factory=list)
    dimensions: dict[DimensionName, DimensionScore]
    matched_required_skills: list[SkillMatchDetail] = Field(default_factory=list)
    unmatched_required_skills: list[str] = Field(default_factory=list)
    matched_preferred_skills: list[SkillMatchDetail] = Field(default_factory=list)
    unmatched_preferred_skills: list[str] = Field(default_factory=list)
    experience_comparison: ExperienceComparison
    education_comparison: EducationComparison
    retrieval_relevance: RetrievalRelevanceDetail
    responsibility_evidence: list[ResponsibilityEvidence] = Field(default_factory=list)
    explanation_reasons: list[str] = Field(default_factory=list)
    scoring_note: str = Field(
        default=(
            "Deterministic job-match score intended for human decision support only; "
            "it is not a probability of hiring or interview success."
        )
    )


ResumeSection = Literal[
    "general",
    "summary",
    "skills",
    "experience",
    "projects",
    "education",
    "certifications",
    "languages",
]


class MatchJobDescriptionRequest(BaseModel):
    """Request payload for matching anonymized resumes against an extracted JD."""

    model_config = ConfigDict(extra="forbid")

    top_k: int = Field(default=10, ge=1, le=100, strict=True)
    section: ResumeSection | None = None
    resume_ids: list[str] | None = Field(default=None, max_length=100)

    @field_validator("top_k", mode="before")
    @classmethod
    def reject_boolean_top_k(cls, value: Any) -> Any:
        """Reject boolean values so True/False are not coerced to 1/0."""
        if isinstance(value, bool):
            raise ValueError("top_k must be an integer, not a boolean.")
        return value

    @field_validator("section", mode="before")
    @classmethod
    def normalize_section(cls, value: Any) -> Any:
        """Normalize case and whitespace for optional resume section filters."""
        if value is None:
            return None
        if isinstance(value, str):
            normalized = value.strip().lower()
            if not normalized:
                raise ValueError("section cannot be empty or whitespace-only.")
            return normalized
        return value


class SkippedCandidate(BaseModel):
    """Safe, PII-free summary for a candidate skipped during matching."""

    model_config = ConfigDict(extra="forbid")

    resume_id: str
    error_code: str
    reason: str


class MatchJobDescriptionResponse(BaseModel):
    """Ranked, explainable resume-JD matching response (no raw text, PII, or paths)."""

    model_config = ConfigDict(extra="forbid")

    success: bool = True
    job_description_id: str
    result_count: int = Field(..., ge=0)
    retrieval_query_source: Literal["structured_jd"] = "structured_jd"
    total_candidates_retrieved: int = Field(..., ge=0)
    results: list[CandidateMatchScore] = Field(default_factory=list)
    skipped_candidates: list[SkippedCandidate] = Field(default_factory=list)
    scoring_note: str = Field(
        default=(
            "Deterministic job-match scores intended for human decision support only; "
            "they are not probabilities of hiring or interview success."
        )
    )
