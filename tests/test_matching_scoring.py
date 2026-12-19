"""Tests for deterministic, explainable Resume-JD matching scoring engine."""

from __future__ import annotations

import json
import uuid

import pytest

from backend.core.config import Settings
from backend.core.exceptions import AppException
from backend.matching.scoring_service import (
    DEFAULT_WEIGHTS,
    compute_max_theoretical_rrf_score,
    score_candidate_match,
)
from backend.models.job_description import JobDescription
from backend.models.rag import CandidateSearchResult, HybridChunkResult
from backend.models.resume import (
    Certification,
    Education,
    Project,
    Resume,
    WorkExperience,
)


def _make_settings(**overrides) -> Settings:
    defaults = {
        "rrf_k": 60,
        "hybrid_semantic_weight": 1.0,
        "hybrid_bm25_weight": 1.0,
        "max_evidence_per_candidate": 3,
    }
    defaults.update(overrides)
    return Settings(**defaults)


def _make_retrieval_result(
    resume_id: str,
    hybrid_score: float,
    section: str = "experience",
    text: str = "Built FastAPI microservices with PostgreSQL.",
) -> CandidateSearchResult:
    chunk = HybridChunkResult(
        chunk_id=f"resume:{resume_id}:0",
        document_id=resume_id,
        document_type="resume",
        section=section,
        chunk_index=0,
        text=text,
        rrf_score=hybrid_score,
        semantic_rank=1,
        bm25_rank=2,
        semantic_score=0.88,
        bm25_score=4.2,
    )
    return CandidateSearchResult(
        resume_id=resume_id,
        hybrid_score=hybrid_score,
        retrieval_sources=["semantic", "bm25"],
        matched_chunk_count=1,
        evidence=[chunk],
        ranking_reasons=["Retrieved through semantic search.", "Retrieved through BM25."],
    )


def test_required_and_preferred_skills_scored_independently_and_no_double_count() -> None:
    resume = Resume(
        resume_id=str(uuid.uuid4()),
        skills=["Python", "Postgres"],
        work_experience=[WorkExperience(technologies=["Python", "Flask"])],
        projects=[Project(technologies=["Python"])],
    )
    jd = JobDescription(
        job_description_id=str(uuid.uuid4()),
        required_skills=["Python", "PostgreSQL"],
        technical_skills=["py", "FastAPI"],  # py duplicates Python; FastAPI is related to Flask (0.25)
        preferred_skills=["Kubernetes", "Python"],  # Python already required!
    )

    result = score_candidate_match(resume, jd, settings=_make_settings())
    req_dim = result.dimensions["required_skills"]
    pref_dim = result.dimensions["preferred_skills"]

    assert req_dim.status == "scored"
    # Unique required: Python (1.0), PostgreSQL (1.0 via alias), FastAPI (0.25 via Flask)
    assert req_dim.raw_score == pytest.approx((1.0 + 1.0 + 0.25) / 3, abs=1e-5)

    assert pref_dim.status == "scored"
    # Unique preferred: Kubernetes only -> 0.0 (genuine zero, NOT insufficient_evidence)
    assert pref_dim.raw_score == 0.0
    assert result.unmatched_preferred_skills == ["Kubernetes"]


def test_missing_skill_evidence_vs_genuine_zero_score() -> None:
    jd = JobDescription(required_skills=["Python", "FastAPI"])

    no_skills_resume = Resume(resume_id=str(uuid.uuid4()), skills=[])
    res_missing = score_candidate_match(no_skills_resume, jd, settings=_make_settings())
    assert res_missing.dimensions["required_skills"].status == "insufficient_evidence"
    assert res_missing.dimensions["required_skills"].raw_score is None
    assert res_missing.dimensions["required_skills"].weighted_contribution == 0.0

    unrelated_resume = Resume(resume_id=str(uuid.uuid4()), skills=["Photoshop", "Excel"])
    res_zero = score_candidate_match(unrelated_resume, jd, settings=_make_settings())
    assert res_zero.dimensions["required_skills"].status == "scored"
    assert res_zero.dimensions["required_skills"].raw_score == 0.0
    assert res_zero.dimensions["required_skills"].weighted_contribution == 0.0


def test_experience_boundaries_and_missing_experience() -> None:
    jd_both = JobDescription(required_experience=4.0, preferred_experience=6.0)

    # Missing candidate experience -> insufficient_evidence (NOT inferred from dates!)
    res_missing = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            total_experience_years=None,
            education=[Education(degree="B.Tech", start_year=2015, end_year=2019)],
        ),
        jd_both,
        settings=_make_settings(),
    )
    assert res_missing.experience_comparison.status == "insufficient_evidence"
    assert res_missing.dimensions["experience"].raw_score is None

    # Below required: 2 / 4 * 0.85 = 0.425
    res_below = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), total_experience_years=2.0),
        jd_both,
        settings=_make_settings(),
    )
    assert res_below.dimensions["experience"].raw_score == pytest.approx(0.425, abs=1e-5)

    # Exactly required: 0.85
    res_req = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), total_experience_years=4.0),
        jd_both,
        settings=_make_settings(),
    )
    assert res_req.dimensions["experience"].raw_score == pytest.approx(0.85, abs=1e-5)

    # Midpoint between required and preferred: 0.85 + 0.15 * 0.5 = 0.925
    res_mid = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), total_experience_years=5.0),
        jd_both,
        settings=_make_settings(),
    )
    assert res_mid.dimensions["experience"].raw_score == pytest.approx(0.925, abs=1e-5)

    # Meets preferred: 1.0
    res_pref = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), total_experience_years=8.0),
        jd_both,
        settings=_make_settings(),
    )
    assert res_pref.dimensions["experience"].raw_score == 1.0


def test_education_ignores_institution_prestige_and_grades() -> None:
    jd = JobDescription(education_requirements=["Bachelor's in Computer Science"])

    cand_a = Resume(
        resume_id=str(uuid.uuid4()),
        education=[
            Education(
                institution="MIT",
                degree="B.Tech",
                field_of_study="Computer Science",
                grade="10.0 CGPA",
            )
        ],
    )
    cand_b = Resume(
        resume_id=str(uuid.uuid4()),
        education=[
            Education(
                institution="Local State College",
                degree="B.Sc",
                field_of_study="Computer Science",
                grade="6.5 CGPA",
            )
        ],
    )

    score_a = score_candidate_match(cand_a, jd, settings=_make_settings())
    score_b = score_candidate_match(cand_b, jd, settings=_make_settings())
    assert score_a.dimensions["education"].raw_score == 1.0
    assert score_b.dimensions["education"].raw_score == 1.0
    assert score_a.overall_score == score_b.overall_score

    # Missing education -> insufficient_evidence
    missing = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), education=[]),
        jd,
        settings=_make_settings(),
    )
    assert missing.dimensions["education"].status == "insufficient_evidence"
    assert missing.dimensions["education"].raw_score is None


def test_retrieval_score_normalization_bounds_and_missing_evidence() -> None:
    settings = _make_settings(
        rrf_k=60,
        hybrid_semantic_weight=1.0,
        hybrid_bm25_weight=1.0,
        max_evidence_per_candidate=3,
    )
    expected_max = ((1.0 + 1.0) / 61) * (1.0 + 0.25 * 2)
    assert compute_max_theoretical_rrf_score(settings) == pytest.approx(expected_max, abs=1e-9)

    rid = str(uuid.uuid4())
    jd = JobDescription(required_skills=["Python"])
    resume = Resume(resume_id=rid, skills=["Python"])

    # Exactly ceiling -> 1.0
    at_max = score_candidate_match(
        resume,
        jd,
        retrieval_result=_make_retrieval_result(rid, expected_max),
        settings=settings,
    )
    assert at_max.dimensions["retrieval_relevance"].raw_score == 1.0

    # Over ceiling -> clamped to 1.0
    over_max = score_candidate_match(
        resume,
        jd,
        retrieval_result=_make_retrieval_result(rid, expected_max * 2),
        settings=settings,
    )
    assert over_max.dimensions["retrieval_relevance"].raw_score == 1.0
    assert 0.0 <= over_max.overall_score <= 100.0

    # Missing retrieval -> insufficient_evidence
    no_ret = score_candidate_match(resume, jd, retrieval_result=None, settings=settings)
    assert no_ret.dimensions["retrieval_relevance"].status == "insufficient_evidence"
    assert no_ret.retrieval_relevance.normalized_score is None


def test_responsibility_qualification_scoring_and_chunk_fallback() -> None:
    jd = JobDescription(
        responsibilities=["Design scalable FastAPI microservices"],
        required_qualifications=["Experience deploying services with Docker"],
    )
    rid = str(uuid.uuid4())

    # Structured resume responsibilities score directly
    resume = Resume(
        resume_id=rid,
        work_experience=[
            WorkExperience(
                responsibilities=["Design scalable FastAPI microservices for payments"]
            )
        ],
    )
    scored = score_candidate_match(resume, jd, settings=_make_settings())
    assert scored.dimensions["responsibilities_qualifications"].status == "scored"
    assert scored.dimensions["responsibilities_qualifications"].raw_score > 0.0
    assert scored.responsibility_evidence[0].source == "resume.work_experience"

    # Fallback to retrieval evidence chunks when structured text is absent
    sparse_resume = Resume(resume_id=rid, work_experience=[], projects=[])
    fallback = score_candidate_match(
        sparse_resume,
        jd,
        retrieval_result=_make_retrieval_result(
            rid,
            0.03,
            section="experience",
            text="Design scalable FastAPI microservices and deploying services with Docker",
        ),
        settings=_make_settings(),
    )
    assert fallback.dimensions["responsibilities_qualifications"].status == "scored"
    assert fallback.responsibility_evidence[0].source == "retrieval_chunk:experience"


def test_jd_omitted_dimensions_renormalize_and_candidate_missing_does_not() -> None:
    # JD omits preferred_skills, education, and responsibilities_qualifications
    jd = JobDescription(
        required_skills=["Python"],
        required_experience=4.0,
    )
    # Active configured weights: required_skills(0.35) + experience(0.20) + retrieval_relevance(0.15) = 0.70
    resume = Resume(
        resume_id=str(uuid.uuid4()),
        skills=["Python"],
        total_experience_years=None,  # Candidate missing experience -> NOT renormalized!
    )
    result = score_candidate_match(resume, jd, retrieval_result=None, settings=_make_settings())

    assert set(result.missing_jd_dimensions) == {
        "preferred_skills",
        "education",
        "responsibilities_qualifications",
    }
    assert sum(result.effective_weights.values()) == pytest.approx(1.0, abs=1e-5)
    assert result.effective_weights["required_skills"] == pytest.approx(0.35 / 0.70, abs=1e-5)
    assert result.effective_weights["experience"] == pytest.approx(0.20 / 0.70, abs=1e-5)
    assert result.effective_weights["retrieval_relevance"] == pytest.approx(0.15 / 0.70, abs=1e-5)

    # Candidate only has evidence for required_skills (effective weight 0.5)
    assert result.evidence_coverage == pytest.approx(0.5, abs=1e-4)
    assert result.overall_score == pytest.approx(50.0, abs=1e-2)
    assert result.dimensions["experience"].status == "insufficient_evidence"
    assert result.dimensions["experience"].weighted_contribution == 0.0
    assert result.dimensions["retrieval_relevance"].status == "insufficient_evidence"


def test_privacy_no_pii_in_output_and_deterministic_repeatability() -> None:
    rid = str(uuid.uuid4())
    jd_id = str(uuid.uuid4())
    resume = Resume(
        resume_id=rid,
        full_name="Aarav Secret",
        email="aarav.secret@example.com",
        phone="+91 98765 43210",
        skills=["Python", "FastAPI", "PostgreSQL"],
        total_experience_years=5.0,
        education=[
            Education(
                institution="Top Secret University",
                degree="B.Tech",
                field_of_study="Computer Science",
                grade="9.8",
            )
        ],
        work_experience=[
            WorkExperience(
                company="Confidential Corp",
                responsibilities=["Build FastAPI backend services"],
                technologies=["Python"],
            )
        ],
        certifications=[Certification(name="AWS Certified Developer")],
    )
    jd = JobDescription(
        job_description_id=jd_id,
        company_name="Hiring Co",
        required_skills=["Python", "FastAPI", "PostgreSQL"],
        preferred_skills=["AWS"],
        required_experience=4.0,
        education_requirements=["Bachelor's in Computer Science"],
        responsibilities=["Build FastAPI backend services"],
    )
    ret = _make_retrieval_result(rid, 0.03)
    settings = _make_settings()

    first = score_candidate_match(resume, jd, retrieval_result=ret, settings=settings)
    second = score_candidate_match(resume, jd, retrieval_result=ret, settings=settings)
    assert first.model_dump() == second.model_dump()
    assert 0.0 <= first.overall_score <= 100.0
    assert "not a probability" in first.scoring_note.lower()

    serialized = json.dumps(first.model_dump())
    for secret in (
        "Aarav Secret",
        "aarav.secret@example.com",
        "98765 43210",
        "Top Secret University",
        "Confidential Corp",
        "9.8",
    ):
        assert secret not in serialized
    assert sum(DEFAULT_WEIGHTS.values()) == pytest.approx(1.0)


def test_education_component_level_scoring_all_cases() -> None:
    jd_both = JobDescription(
        required_skills=["Python"],
        education_requirements=["Bachelor's in Computer Science"],
    )
    settings = _make_settings()

    # 1. Both degree and field present and matching -> 1.0
    both_ok = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="B.Tech", field_of_study="Computer Science")],
        ),
        jd_both,
        settings=settings,
    )
    assert both_ok.dimensions["education"].status == "scored"
    assert both_ok.dimensions["education"].raw_score == 1.0
    assert both_ok.education_comparison.degree_status == "scored"
    assert both_ok.education_comparison.field_status == "scored"

    # 2. Degree present, field missing -> 0.7 (NOT 1.0!)
    deg_only = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="B.Tech", field_of_study=None)],
        ),
        jd_both,
        settings=settings,
    )
    assert deg_only.dimensions["education"].status == "scored"
    assert deg_only.dimensions["education"].raw_score == pytest.approx(0.7, abs=1e-5)
    assert deg_only.education_comparison.degree_status == "scored"
    assert deg_only.education_comparison.field_status == "insufficient_evidence"

    # 3. Field present, degree missing -> 0.3
    field_only = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree=None, field_of_study="Computer Science")],
        ),
        jd_both,
        settings=settings,
    )
    assert field_only.dimensions["education"].status == "scored"
    assert field_only.dimensions["education"].raw_score == pytest.approx(0.3, abs=1e-5)
    assert field_only.education_comparison.degree_status == "insufficient_evidence"
    assert field_only.education_comparison.field_status == "scored"

    # 4. Both missing -> insufficient_evidence
    both_missing = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), skills=["Python"], education=[]),
        jd_both,
        settings=settings,
    )
    assert both_missing.dimensions["education"].status == "insufficient_evidence"
    assert both_missing.dimensions["education"].raw_score is None

    # 5. Genuine degree mismatch (high_school vs bachelors -> 0.0) with matching field -> 0.3
    deg_mismatch = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="High School", field_of_study="Computer Science")],
        ),
        jd_both,
        settings=settings,
    )
    assert deg_mismatch.education_comparison.degree_score == 0.0
    assert deg_mismatch.education_comparison.field_score == 1.0
    assert deg_mismatch.dimensions["education"].raw_score == pytest.approx(0.3, abs=1e-5)

    # 6. Genuine field mismatch (Physics vs Computer Science -> 0.0) with matching degree -> 0.7
    field_mismatch = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="B.Sc", field_of_study="Physics")],
        ),
        jd_both,
        settings=settings,
    )
    assert field_mismatch.education_comparison.degree_score == 1.0
    assert field_mismatch.education_comparison.field_score == 0.0
    assert field_mismatch.dimensions["education"].raw_score == pytest.approx(0.7, abs=1e-5)

    # 7. JD specifies degree only
    jd_deg_only = JobDescription(education_requirements=["Master's degree"])
    res_deg = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), education=[Education(degree="M.Tech")]),
        jd_deg_only,
        settings=settings,
    )
    assert res_deg.dimensions["education"].raw_score == 1.0
    assert res_deg.education_comparison.field_status == "not_applicable"

    # 8. JD specifies field only
    jd_field_only = JobDescription(education_requirements=["Background in Computer Science"])
    res_field = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            education=[Education(field_of_study="Computer Science")],
        ),
        jd_field_only,
        settings=settings,
    )
    assert res_field.dimensions["education"].raw_score == 1.0
    assert res_field.education_comparison.degree_status == "not_applicable"


def test_unsupported_vs_omitted_education_and_unscorable_jds() -> None:
    settings = _make_settings()
    resume = Resume(resume_id=str(uuid.uuid4()), skills=["Python"])

    # Unsupported education alongside a valid dimension stays in denominator (not not_applicable)
    jd_mixed = JobDescription(
        required_skills=["Python"],
        education_requirements=["Strong academic pedigree in liberal arts"],
    )
    mixed = score_candidate_match(resume, jd_mixed, settings=settings)
    assert mixed.dimensions["education"].status == "unsupported_requirement"
    assert mixed.dimensions["education"].raw_score is None
    assert mixed.dimensions["education"].weighted_contribution == 0.0
    assert "education" not in mixed.missing_jd_dimensions
    assert mixed.education_comparison.jd_requirements == [
        "Strong academic pedigree in liberal arts"
    ]
    assert mixed.effective_weights["education"] > 0.0

    # Omitted education -> not_applicable and excluded/renormalized
    jd_omitted = JobDescription(required_skills=["Python"])
    omitted = score_candidate_match(resume, jd_omitted, settings=settings)
    assert omitted.dimensions["education"].status == "not_applicable"
    assert "education" in omitted.missing_jd_dimensions
    assert omitted.effective_weights["education"] == 0.0

    # Empty JD -> 422 unscorable_job_description
    with pytest.raises(AppException) as empty_exc:
        score_candidate_match(resume, JobDescription(), settings=settings)
    assert empty_exc.value.status_code == 422
    assert empty_exc.value.code == "unscorable_job_description"

    # JD with only unsupported education text -> 422 unscorable_job_description
    with pytest.raises(AppException) as unsupp_exc:
        score_candidate_match(
            resume,
            JobDescription(education_requirements=["Equivalent academic experience"]),
            settings=settings,
        )
    assert unsupp_exc.value.status_code == 422
    assert unsupp_exc.value.code == "unscorable_job_description"


def test_custom_weights_validation() -> None:
    settings = _make_settings()
    resume = Resume(resume_id=str(uuid.uuid4()), skills=["Python"])
    jd = JobDescription(required_skills=["Python"])

    # Missing dimension
    missing = dict(DEFAULT_WEIGHTS)
    missing.pop("education")
    with pytest.raises(AppException) as exc:
        score_candidate_match(resume, jd, settings=settings, weights=missing)
    assert exc.value.code == "invalid_scoring_weights"

    # Extra dimension
    extra = dict(DEFAULT_WEIGHTS)
    extra["unexpected"] = 0.1  # type: ignore[index]
    with pytest.raises(AppException) as exc:
        score_candidate_match(resume, jd, settings=settings, weights=extra)
    assert exc.value.code == "invalid_scoring_weights"

    # Negative, NaN, inf, -inf, boolean, all-zero
    for bad_val in (-0.1, float("nan"), float("inf"), float("-inf"), True, False, "0.5"):
        bad = dict(DEFAULT_WEIGHTS)
        bad["required_skills"] = bad_val  # type: ignore[assignment]
        with pytest.raises(AppException) as exc:
            score_candidate_match(resume, jd, settings=settings, weights=bad)
        assert exc.value.code == "invalid_scoring_weights"

    all_zero = {k: 0.0 for k in DEFAULT_WEIGHTS}
    with pytest.raises(AppException) as exc:
        score_candidate_match(resume, jd, settings=settings, weights=all_zero)
    assert exc.value.code == "invalid_scoring_weights"

    # Valid custom weights succeed
    valid = {
        "required_skills": 1.0,
        "preferred_skills": 0.0,
        "experience": 0.0,
        "education": 0.0,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }
    res = score_candidate_match(resume, jd, settings=settings, weights=valid)
    assert res.overall_score == 100.0


def test_retrieval_identity_validation() -> None:
    settings = _make_settings()
    jd = JobDescription(required_skills=["Python"])
    rid = str(uuid.uuid4())
    other_id = str(uuid.uuid4())

    # Matching ID succeeds
    ok = score_candidate_match(
        Resume(resume_id=rid, skills=["Python"]),
        jd,
        retrieval_result=_make_retrieval_result(rid, 0.03),
        settings=settings,
    )
    assert ok.dimensions["retrieval_relevance"].status == "scored"

    # Mismatched retrieval_result.resume_id rejected
    with pytest.raises(AppException) as mismatch_exc:
        score_candidate_match(
            Resume(resume_id=rid, skills=["Python"]),
            jd,
            retrieval_result=_make_retrieval_result(other_id, 0.03),
            settings=settings,
        )
    assert mismatch_exc.value.status_code == 400
    assert mismatch_exc.value.code == "retrieval_candidate_mismatch"

    # Mismatched evidence chunk document_id rejected
    bad_chunk_ret = _make_retrieval_result(rid, 0.03)
    bad_chunk_ret.evidence[0].document_id = other_id
    with pytest.raises(AppException) as chunk_exc:
        score_candidate_match(
            Resume(resume_id=rid, skills=["Python"]),
            jd,
            retrieval_result=bad_chunk_ret,
            settings=settings,
        )
    assert chunk_exc.value.code == "retrieval_candidate_mismatch"

    # Missing resume.resume_id rejected when retrieval_result supplied
    with pytest.raises(AppException) as no_id_exc:
        score_candidate_match(
            Resume(resume_id=None, skills=["Python"]),
            jd,
            retrieval_result=_make_retrieval_result(rid, 0.03),
            settings=settings,
        )
    assert no_id_exc.value.status_code == 400
    assert no_id_exc.value.code == "missing_resume_id"


def test_explainability_excerpts_are_bounded_and_sanitized() -> None:
    rid = str(uuid.uuid4())
    long_text = (
        "Worked at SecretEmployer Inc and graduated from SecretCollege. "
        "Reach me at cand.private@example.com or +91 98765 43210 or https://secret.example.com "
        r"or C:\Users\private\resume.pdf while building FastAPI microservices "
        + ("scaling APIs " * 25)
    )
    resume = Resume(
        resume_id=rid,
        full_name="Private Candidate",
        email="cand.private@example.com",
        phone="+91 98765 43210",
        skills=["FastAPI"],
        education=[Education(institution="SecretCollege", degree="B.Tech")],
        work_experience=[
            WorkExperience(
                company="SecretEmployer Inc",
                responsibilities=[long_text],
                technologies=["FastAPI"],
            )
        ],
    )
    jd = JobDescription(
        required_skills=["FastAPI"],
        responsibilities=["building FastAPI microservices"],
    )
    ret = _make_retrieval_result(rid, 0.03, text=long_text)
    result = score_candidate_match(resume, jd, retrieval_result=ret, settings=_make_settings())

    serialized = json.dumps(result.model_dump())
    assert "evidence_chunks" not in result.retrieval_relevance.model_dump()
    assert len(result.retrieval_relevance.evidence_excerpts) == 1
    assert len(result.retrieval_relevance.evidence_excerpts[0].excerpt) <= 180
    assert len(result.responsibility_evidence[0].matched_excerpt or "") <= 180

    for leak in (
        "SecretEmployer Inc",
        "SecretCollege",
        "cand.private@example.com",
        "98765 43210",
        "https://secret.example.com",
        r"C:\Users\private\resume.pdf",
        "Private Candidate",
    ):
        assert leak not in serialized


def test_custom_relative_weights_gt_one_and_overflow_handling() -> None:
    settings = _make_settings()
    resume = Resume(
        resume_id=str(uuid.uuid4()),
        skills=["Python"],
        education=[Education(degree="B.Tech", field_of_study="Computer Science")],
    )
    jd = JobDescription(
        required_skills=["Python"],
        education_requirements=["Bachelor's in Computer Science"],
    )

    # Relative weights > 1.0 are valid and normalize into [0, 1] effective weights.
    rel_weights = {
        "required_skills": 3.0,
        "preferred_skills": 0.0,
        "experience": 0.0,
        "education": 1.0,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }
    res = score_candidate_match(resume, jd, settings=settings, weights=rel_weights)
    assert res.dimensions["required_skills"].configured_weight == 3.0
    assert res.effective_weights["required_skills"] == pytest.approx(0.75, abs=1e-6)
    assert res.effective_weights["education"] == pytest.approx(0.25, abs=1e-6)
    assert sum(res.effective_weights.values()) == pytest.approx(1.0, abs=1e-6)
    assert res.overall_score == 100.0

    # Very large finite weights whose sum overflows float64 must fail cleanly.
    overflow_weights = {
        "required_skills": 1e308,
        "preferred_skills": 1e308,
        "experience": 0.0,
        "education": 0.0,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }
    with pytest.raises(AppException) as ov_exc:
        score_candidate_match(resume, jd, settings=settings, weights=overflow_weights)
    assert ov_exc.value.status_code == 400
    assert ov_exc.value.code == "invalid_scoring_weights"

    # Extremely large Python integer overflowing float(val) must also raise 400 cleanly.
    huge_int_weights = {
        "required_skills": 10**1000,
        "preferred_skills": 0.0,
        "experience": 0.0,
        "education": 0.0,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }
    with pytest.raises(AppException) as huge_exc:
        score_candidate_match(resume, jd, settings=settings, weights=huge_int_weights)
    assert huge_exc.value.status_code == 400
    assert huge_exc.value.code == "invalid_scoring_weights"

    # Small positive weight (1e-7) must retain precision in configured_weight / effective_weight.
    tiny_weights = {
        "required_skills": 1e-7,
        "preferred_skills": 0.0,
        "experience": 0.0,
        "education": 0.0,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }
    tiny_res = score_candidate_match(resume, jd, settings=settings, weights=tiny_weights)
    assert tiny_res.dimensions["required_skills"].configured_weight == 1e-7
    assert tiny_res.configured_weights["required_skills"] == 1e-7
    assert tiny_res.effective_weights["required_skills"] == 1.0
    assert tiny_res.overall_score == 100.0


def test_education_component_coverage_all_four_cases() -> None:
    settings = _make_settings()
    jd = JobDescription(
        required_skills=["Python"],
        education_requirements=["Bachelor's in Computer Science"],
    )
    edu_only_weights = {
        "required_skills": 0.0,
        "preferred_skills": 0.0,
        "experience": 0.0,
        "education": 1.0,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }

    # 1. Both present -> coverage 1.0, score 1.0
    both = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="B.Tech", field_of_study="Computer Science")],
        ),
        jd,
        settings=settings,
        weights=edu_only_weights,
    )
    assert both.dimensions["education"].raw_score == 1.0
    assert both.education_comparison.evidence_coverage == 1.0
    assert both.evidence_coverage == 1.0

    # 2. Degree present, field missing -> coverage 0.70, score 0.70
    deg_only = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="B.Tech", field_of_study=None)],
        ),
        jd,
        settings=settings,
        weights=edu_only_weights,
    )
    assert deg_only.dimensions["education"].raw_score == pytest.approx(0.7, abs=1e-6)
    assert deg_only.education_comparison.evidence_coverage == pytest.approx(0.7, abs=1e-6)
    assert deg_only.evidence_coverage == pytest.approx(0.7, abs=1e-4)

    # 3. Field present, degree missing -> coverage 0.30, score 0.30
    field_only = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree=None, field_of_study="Computer Science")],
        ),
        jd,
        settings=settings,
        weights=edu_only_weights,
    )
    assert field_only.dimensions["education"].raw_score == pytest.approx(0.3, abs=1e-6)
    assert field_only.education_comparison.evidence_coverage == pytest.approx(0.3, abs=1e-6)
    assert field_only.evidence_coverage == pytest.approx(0.3, abs=1e-4)

    # 4. Both missing -> insufficient_evidence, coverage 0.0
    neither = score_candidate_match(
        Resume(resume_id=str(uuid.uuid4()), skills=["Python"], education=[]),
        jd,
        settings=settings,
        weights=edu_only_weights,
    )
    assert neither.dimensions["education"].status == "insufficient_evidence"
    assert neither.education_comparison.evidence_coverage == 0.0
    assert neither.evidence_coverage == 0.0

    # Genuine mismatch with available evidence still counts as full evidence coverage (1.0)
    mismatch = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="High School", field_of_study="Computer Science")],
        ),
        jd,
        settings=settings,
        weights=edu_only_weights,
    )
    assert mismatch.dimensions["education"].raw_score == pytest.approx(0.3, abs=1e-6)
    assert mismatch.education_comparison.evidence_coverage == 1.0
    assert mismatch.evidence_coverage == 1.0

    # Mixed weights verify effective_weight * education_component_coverage contribution
    mixed_weights = {
        "required_skills": 0.5,
        "preferred_skills": 0.0,
        "experience": 0.0,
        "education": 0.5,
        "retrieval_relevance": 0.0,
        "responsibilities_qualifications": 0.0,
    }
    mixed = score_candidate_match(
        Resume(
            resume_id=str(uuid.uuid4()),
            skills=["Python"],
            education=[Education(degree="B.Tech", field_of_study=None)],
        ),
        jd,
        settings=settings,
        weights=mixed_weights,
    )
    # 0.5 (required_skills full) + 0.5 * 0.7 (education degree-only) = 0.85
    assert mixed.evidence_coverage == pytest.approx(0.85, abs=1e-4)
    assert mixed.overall_score == pytest.approx(85.0, abs=1e-2)
