"""Tests for deterministic skill normalization, aliases, and evidence collection."""

from __future__ import annotations

import pytest

from backend.matching.skill_normalizer import (
    RELATED_SKILLS,
    build_jd_skill_requirements,
    canonicalize_skill,
    collect_candidate_skills,
    match_skill,
    normalize_skill_text,
)
from backend.models.job_description import JobDescription
from backend.models.resume import (
    Certification,
    Education,
    Project,
    Resume,
    WorkExperience,
)


@pytest.mark.parametrize(
    ("raw_input", "expected_canonical"),
    [
        ("js", "JavaScript"),
        ("JS", "JavaScript"),
        ("py", "Python"),
        ("python3", "Python"),
        ("Postgres", "PostgreSQL"),
        ("postgresql", "PostgreSQL"),
        ("Node.js", "Node.js"),
        ("nodejs", "Node.js"),
        ("ReactJS", "React"),
        ("ML", "Machine Learning"),
        ("NLP", "Natural Language Processing"),
        ("K8s", "Kubernetes"),
        ("C++", "C++"),
        ("cpp", "C++"),
        ("C#", "C#"),
        ("csharp", "C#"),
        (".NET", ".NET"),
        ("ASP.NET", "ASP.NET"),
        ("CI/CD", "CI/CD"),
        ("gRPC", "gRPC"),
        ("Pydantic v2", "Pydantic v2"),
        ("ISO-27001", "ISO-27001"),
    ],
)
def test_canonicalize_skill_variants_and_technical_tokens(
    raw_input: str, expected_canonical: str
) -> None:
    canonical, _, _ = canonicalize_skill(raw_input)
    assert canonical == expected_canonical


def test_exact_case_insensitive_and_alias_matches() -> None:
    resume = Resume(skills=["python", "Postgres", "k8s", "CI/CD", "C++", "C#"])
    cand = collect_candidate_skills(resume)

    exact = match_skill("Python", cand)
    assert exact.match_type == "exact"
    assert exact.score == 1.0
    assert exact.canonical_matched == "Python"

    alias_pg = match_skill("PostgreSQL", cand)
    assert alias_pg.match_type == "alias"
    assert alias_pg.score == 1.0
    assert alias_pg.canonical_matched == "PostgreSQL"

    alias_k8s = match_skill("Kubernetes", cand)
    assert alias_k8s.match_type == "alias"
    assert alias_k8s.score == 1.0

    # Technical punctuation preserved distinctly
    assert match_skill("C++", cand).score == 1.0
    assert match_skill("C#", cand).score == 1.0
    assert match_skill("CI/CD", cand).score == 1.0


def test_partial_and_curated_related_skill_matches() -> None:
    resume = Resume(skills=["React Native", "Flask", "Docker"])
    cand = collect_candidate_skills(resume)

    # Conservative token-boundary partial match (0.5)
    partial = match_skill("React", cand)
    assert partial.match_type == "partial"
    assert partial.score == 0.5
    assert partial.canonical_matched == "React Native"

    # Curated related-skill matches (0.25)
    rel_fastapi = match_skill("FastAPI", cand)
    assert rel_fastapi.match_type == "related"
    assert rel_fastapi.score == 0.25
    assert rel_fastapi.canonical_matched == "Flask"

    rel_k8s = match_skill("Kubernetes", cand)
    assert rel_k8s.match_type == "related"
    assert rel_k8s.score == 0.25
    assert rel_k8s.canonical_matched == "Docker"


def test_no_false_java_javascript_or_substring_equivalence() -> None:
    resume = Resume(skills=["JavaScript", "PostgreSQL", "C#"])
    cand = collect_candidate_skills(resume)

    assert match_skill("Java", cand).match_type == "none"
    assert match_skill("Java", cand).score == 0.0
    assert match_skill("SQL", cand).match_type == "none"
    assert match_skill("SQL", cand).score == 0.0
    assert match_skill("C++", cand).match_type == "none"
    assert match_skill("C++", cand).score == 0.0

    # Reverse direction: Java must not match JavaScript
    java_only = collect_candidate_skills(Resume(skills=["Java"]))
    assert match_skill("JavaScript", java_only).match_type == "none"
    assert match_skill("JavaScript", java_only).score == 0.0


def test_collect_candidate_skills_deduplicates_and_tracks_provenance() -> None:
    resume = Resume(
        full_name="Priya Sharma",
        email="priya@example.com",
        phone="+91 98765 43210",
        skills=["Python", "py"],
        work_experience=[
            WorkExperience(
                company="SecretCorp",
                job_title="Engineer",
                technologies=["python", "FastAPI"],
            )
        ],
        projects=[
            Project(
                name="API Service",
                technologies=["PostgreSQL", "Python"],
            )
        ],
        certifications=[
            Certification(name="AWS Certified Solutions Architect"),
            Certification(name="PMP Leadership"),  # Must NOT invent unknown skill
        ],
        education=[
            Education(institution="IIT Bombay", degree="B.Tech"),
        ],
    )
    cand = collect_candidate_skills(resume)

    py_key = normalize_skill_text("Python")
    assert py_key in cand
    assert cand[py_key].canonical_skill == "Python"
    assert cand[py_key].sources == [
        "resume.projects",
        "resume.skills",
        "resume.work_experience",
    ]

    assert "aws" in cand
    assert cand["aws"].sources == ["resume.certifications"]
    assert "pmp leadership" not in cand
    assert "secretcorp" not in cand
    assert "iit bombay" not in cand
    assert "priya sharma" not in cand


def test_build_jd_skill_requirements_prevents_double_counting() -> None:
    jd = JobDescription(
        required_skills=["Python", "PostgreSQL"],
        technical_skills=["py", "postgres", "FastAPI"],
        preferred_skills=["Kubernetes", "Python"],  # Python already required!
        soft_skills=["Communication", "k8s"],  # k8s already preferred!
    )
    required, preferred = build_jd_skill_requirements(jd)

    assert required == ["Python", "PostgreSQL", "FastAPI"]
    assert preferred == ["Kubernetes", "Communication"]


def test_certification_extraction_preserves_csharp_fsharp_and_skips_short_abbrevs() -> None:
    resume = Resume(
        certifications=[
            Certification(name="Microsoft Certified: C# Developer"),
            Certification(name="Functional Programming in F#"),
            Certification(name="AWS Certified Solutions Architect"),
            Certification(name="Modern JS Fundamentals"),
            Certification(name="Applied ML and DL Seminar"),
        ]
    )
    cand = collect_candidate_skills(resume)

    assert "c#" in cand
    assert cand["c#"].canonical_skill == "C#"
    assert cand["c#"].sources == ["resume.certifications"]

    assert "f#" in cand
    assert cand["f#"].canonical_skill == "F#"
    assert cand["f#"].sources == ["resume.certifications"]

    assert "aws" in cand
    assert cand["aws"].sources == ["resume.certifications"]

    # Ambiguous <=2-char abbreviations must still be skipped in free-form cert titles.
    assert "javascript" not in cand
    assert "machine learning" not in cand
    assert "deep learning" not in cand


def test_related_skills_map_is_symmetric() -> None:
    for skill, targets in RELATED_SKILLS.items():
        for target in targets:
            assert skill in RELATED_SKILLS.get(target, frozenset()), (
                f"Asymmetric related skill entry: '{skill}' -> '{target}'"
            )

    # Specifically verify bidirectional scikit-learn <-> Machine Learning.
    sk_cand = collect_candidate_skills(Resume(skills=["scikit-learn"]))
    ml_cand = collect_candidate_skills(Resume(skills=["Machine Learning"]))
    assert match_skill("Machine Learning", sk_cand).match_type == "related"
    assert match_skill("scikit-learn", ml_cand).match_type == "related"
