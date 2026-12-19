"""Deterministic skill normalization, alias mapping, and evidence collection."""

from __future__ import annotations

import re

from backend.models.job_description import JobDescription
from backend.models.matching import (
    CandidateSkillEvidence,
    SkillMatchDetail,
    SkillProvenance,
)
from backend.models.resume import Resume

EXACT_MATCH_SCORE = 1.0
ALIAS_MATCH_SCORE = 1.0
PARTIAL_MATCH_SCORE = 0.5
RELATED_MATCH_SCORE = 0.25

# Small, explicit, auditable alias map: normalized variant -> canonical skill name.
# Ambiguous abbreviations (e.g., "tf" for TensorFlow vs Terraform) are intentionally omitted.
# Java and JavaScript are strictly distinct and never aliased or related.
SKILL_ALIASES: dict[str, str] = {
    "js": "JavaScript",
    "ecmascript": "JavaScript",
    "javascript": "JavaScript",
    "ts": "TypeScript",
    "typescript": "TypeScript",
    "py": "Python",
    "python": "Python",
    "python3": "Python",
    "python 3": "Python",
    "postgres": "PostgreSQL",
    "postgresql": "PostgreSQL",
    "psql": "PostgreSQL",
    "node": "Node.js",
    "nodejs": "Node.js",
    "node.js": "Node.js",
    "react": "React",
    "reactjs": "React",
    "react.js": "React",
    "vue": "Vue.js",
    "vuejs": "Vue.js",
    "vue.js": "Vue.js",
    "next": "Next.js",
    "nextjs": "Next.js",
    "next.js": "Next.js",
    "ml": "Machine Learning",
    "machine learning": "Machine Learning",
    "dl": "Deep Learning",
    "deep learning": "Deep Learning",
    "nlp": "Natural Language Processing",
    "natural language processing": "Natural Language Processing",
    "k8s": "Kubernetes",
    "kubernetes": "Kubernetes",
    "c++": "C++",
    "cpp": "C++",
    "c#": "C#",
    "csharp": "C#",
    "f#": "F#",
    "fsharp": "F#",
    ".net": ".NET",
    "dotnet": ".NET",
    "asp.net": "ASP.NET",
    "aspnet": "ASP.NET",
    "ci/cd": "CI/CD",
    "cicd": "CI/CD",
    "ci cd": "CI/CD",
    "grpc": "gRPC",
    "pydantic v2": "Pydantic v2",
    "pydantic2": "Pydantic v2",
    "iso-27001": "ISO-27001",
    "iso 27001": "ISO-27001",
    "iso27001": "ISO-27001",
    "aws": "AWS",
    "amazon web services": "AWS",
    "gcp": "GCP",
    "google cloud": "GCP",
    "google cloud platform": "GCP",
    "azure": "Azure",
    "microsoft azure": "Azure",
    "java": "Java",
    "fastapi": "FastAPI",
    "flask": "Flask",
    "django": "Django",
    "mysql": "MySQL",
    "sqlite": "SQLite",
    "docker": "Docker",
    "terraform": "Terraform",
    "kafka": "Kafka",
    "elasticsearch": "Elasticsearch",
    "snowflake": "Snowflake",
    "databricks": "Databricks",
    "langchain": "LangChain",
    "langgraph": "LangGraph",
    "spring boot": "Spring Boot",
    "angular": "Angular",
    "pytorch": "PyTorch",
    "tensorflow": "TensorFlow",
    "scikit-learn": "scikit-learn",
    "sklearn": "scikit-learn",
}

# Explicitly curated, auditable related-skill relationships (score = 0.25).
# Relationships are never inferred dynamically at runtime.
# Java and JavaScript are intentionally NOT related.
RELATED_SKILLS: dict[str, frozenset[str]] = {
    "fastapi": frozenset({"flask", "django"}),
    "flask": frozenset({"fastapi", "django"}),
    "django": frozenset({"fastapi", "flask"}),
    "postgresql": frozenset({"mysql", "sqlite"}),
    "mysql": frozenset({"postgresql", "sqlite"}),
    "sqlite": frozenset({"postgresql", "mysql"}),
    "react": frozenset({"vue.js", "next.js", "angular"}),
    "vue.js": frozenset({"react", "angular"}),
    "next.js": frozenset({"react"}),
    "angular": frozenset({"react", "vue.js"}),
    "docker": frozenset({"kubernetes"}),
    "kubernetes": frozenset({"docker"}),
    "aws": frozenset({"gcp", "azure"}),
    "gcp": frozenset({"aws", "azure"}),
    "azure": frozenset({"aws", "gcp"}),
    "pytorch": frozenset({"tensorflow"}),
    "tensorflow": frozenset({"pytorch"}),
    "scikit-learn": frozenset({"machine learning"}),
    "machine learning": frozenset({"scikit-learn"}),
}

# Unambiguous short technical names permitted inside certification titles.
_EXACT_SHORT_CERT_SKILLS: frozenset[str] = frozenset({"c#", "f#"})

_PRESERVE_PUNCT_RE = re.compile(r"[^a-z0-9+#./-]+")
_TRAILING_EDGE_PUNCT_RE = re.compile(r"^[\s,;:()\[\]{}]+|[\s,;:()\[\]{}]+$")


def normalize_skill_text(text: str) -> str:
    """Normalize skill text case-insensitively while preserving technical punctuation."""
    cleaned = _TRAILING_EDGE_PUNCT_RE.sub("", text.strip().lower())
    cleaned = _PRESERVE_PUNCT_RE.sub(" ", cleaned)
    cleaned = re.sub(r"\s+", " ", cleaned).strip()
    return cleaned


def canonicalize_skill(raw_skill: str) -> tuple[str, str, bool]:
    """Return (canonical_display, canonical_key, used_alias) for a raw skill string."""
    normalized = normalize_skill_text(raw_skill)
    if not normalized:
        return "", "", False

    mapped = SKILL_ALIASES.get(normalized)
    if mapped is not None:
        mapped_key = normalize_skill_text(mapped)
        # Distinguish a true alias variant (e.g., "js" -> "JavaScript") from identical casing.
        used_alias = normalized != mapped_key
        return mapped, mapped_key, used_alias

    return _TRAILING_EDGE_PUNCT_RE.sub("", raw_skill.strip()), normalized, False


def _skill_tokens(normalized: str) -> tuple[str, ...]:
    """Split a normalized skill name into discrete tokens preserving C++, C#, Node.js, CI/CD."""
    if not normalized:
        return ()
    return tuple(tok for tok in normalized.split(" ") if tok)


def _is_contiguous_subsequence(shorter: tuple[str, ...], longer: tuple[str, ...]) -> bool:
    """Return True if shorter appears as a proper contiguous token slice inside longer."""
    if not shorter or len(shorter) >= len(longer):
        return False
    width = len(shorter)
    for start in range(len(longer) - width + 1):
        if longer[start : start + width] == shorter:
            return True
    return False


def _extract_skills_from_certification(cert_name: str) -> list[str]:
    """Extract only explicitly recognized canonical skills mentioned inside a cert name."""
    normalized = normalize_skill_text(cert_name)
    if not normalized:
        return []

    tokens = _skill_tokens(normalized)
    found: list[str] = []
    seen: set[str] = set()

    # Check multi-word and single-word known aliases on exact token boundaries only.
    for alias_key, canonical in SKILL_ALIASES.items():
        alias_tokens = _skill_tokens(alias_key)
        if not alias_tokens:
            continue
        # Skip ambiguous short single-token abbreviations ("js", "ts", "py", "ml", "dl")
        # inside free-form certification titles, while preserving unambiguous "c#" and "f#".
        if (
            len(alias_tokens) == 1
            and len(alias_tokens[0]) <= 2
            and alias_tokens[0] not in _EXACT_SHORT_CERT_SKILLS
        ):
            continue
        if alias_tokens == tokens or _is_contiguous_subsequence(alias_tokens, tokens):
            canon_key = normalize_skill_text(canonical)
            if canon_key not in seen:
                seen.add(canon_key)
                found.append(canonical)
    return found


def collect_candidate_skills(resume: Resume) -> dict[str, CandidateSkillEvidence]:
    """Collect deduplicated canonical candidate skills from safe structured Resume fields.

    Uses only Resume.skills, WorkExperience.technologies, Project.technologies, and
    explicitly recognized technology names in Certification.name. Never reads PII,
    employer names, institution names, grades, dates, or locations.
    """
    evidence_map: dict[str, CandidateSkillEvidence] = {}

    def _record(raw_term: str, source: SkillProvenance) -> None:
        canonical, key, _ = canonicalize_skill(raw_term)
        if not key:
            return
        stripped_raw = raw_term.strip()
        existing = evidence_map.get(key)
        if existing is None:
            evidence_map[key] = CandidateSkillEvidence(
                canonical_skill=canonical,
                raw_terms=[stripped_raw] if stripped_raw else [],
                sources=[source],
            )
            return
        if stripped_raw and stripped_raw not in existing.raw_terms:
            existing.raw_terms.append(stripped_raw)
        if source not in existing.sources:
            existing.sources.append(source)

    for skill in resume.skills:
        _record(skill, "resume.skills")

    for exp in resume.work_experience:
        for tech in exp.technologies:
            _record(tech, "resume.work_experience")

    for project in resume.projects:
        for tech in project.technologies:
            _record(tech, "resume.projects")

    for cert in resume.certifications:
        if cert.name:
            for matched_canonical in _extract_skills_from_certification(cert.name):
                _record(matched_canonical, "resume.certifications")

    # Sort raw_terms and sources for deterministic output.
    for entry in evidence_map.values():
        entry.raw_terms.sort()
        entry.sources.sort()

    return evidence_map


def build_jd_skill_requirements(jd: JobDescription) -> tuple[list[str], list[str]]:
    """Build deduplicated (required_list, preferred_list) without double counting.

    - Required = required_skills + technical_skills not already present.
    - Preferred = preferred_skills + soft_skills not already in required or preferred.
    """
    required: list[str] = []
    required_keys: set[str] = set()

    for raw in (*jd.required_skills, *jd.technical_skills):
        canonical, key, _ = canonicalize_skill(raw)
        if key and key not in required_keys:
            required_keys.add(key)
            required.append(raw.strip())

    preferred: list[str] = []
    preferred_keys: set[str] = set()

    for raw in (*jd.preferred_skills, *jd.soft_skills):
        canonical, key, _ = canonicalize_skill(raw)
        if key and key not in required_keys and key not in preferred_keys:
            preferred_keys.add(key)
            preferred.append(raw.strip())

    return required, preferred


def match_skill(
    requested_skill: str,
    candidate_skills: dict[str, CandidateSkillEvidence],
) -> SkillMatchDetail:
    """Match a single requested JD skill deterministically against candidate skills."""
    canonical_req, req_key, req_used_alias = canonicalize_skill(requested_skill)
    if not req_key or not candidate_skills:
        return SkillMatchDetail(
            requested_skill=requested_skill,
            canonical_requested=canonical_req or requested_skill,
            match_type="none",
            score=0.0,
            explanation=f"No supported match found for '{requested_skill}'.",
        )

    # 1. Exact or canonical alias match (1.0)
    direct = candidate_skills.get(req_key)
    if direct is not None:
        raw_req_norm = normalize_skill_text(requested_skill)
        exact_raw = any(normalize_skill_text(t) == raw_req_norm for t in direct.raw_terms)
        is_exact = exact_raw and not req_used_alias
        match_type = "exact" if is_exact else "alias"
        score = EXACT_MATCH_SCORE if is_exact else ALIAS_MATCH_SCORE
        matched_term = direct.raw_terms[0] if direct.raw_terms else direct.canonical_skill
        return SkillMatchDetail(
            requested_skill=requested_skill,
            canonical_requested=canonical_req,
            matched_skill=matched_term,
            canonical_matched=direct.canonical_skill,
            match_type=match_type,
            score=score,
            sources=list(direct.sources),
            explanation=(
                f"{match_type.capitalize()} match for '{requested_skill}' via "
                f"'{direct.canonical_skill}' ({', '.join(direct.sources)})."
            ),
        )

    req_tokens = _skill_tokens(req_key)
    best_partial: tuple[str, CandidateSkillEvidence] | None = None
    best_related: tuple[str, CandidateSkillEvidence] | None = None
    related_targets = RELATED_SKILLS.get(req_key, frozenset())

    for cand_key in sorted(candidate_skills.keys()):
        cand_evidence = candidate_skills[cand_key]
        cand_tokens = _skill_tokens(cand_key)

        # 2. Conservative contiguous token-boundary phrase match (0.5)
        if best_partial is None and (
            _is_contiguous_subsequence(req_tokens, cand_tokens)
            or _is_contiguous_subsequence(cand_tokens, req_tokens)
        ):
            best_partial = (cand_key, cand_evidence)

        # 3. Explicitly curated related-skill match (0.25)
        if best_related is None and cand_key in related_targets:
            best_related = (cand_key, cand_evidence)

    if best_partial is not None:
        _, cand_evidence = best_partial
        matched_term = (
            cand_evidence.raw_terms[0]
            if cand_evidence.raw_terms
            else cand_evidence.canonical_skill
        )
        return SkillMatchDetail(
            requested_skill=requested_skill,
            canonical_requested=canonical_req,
            matched_skill=matched_term,
            canonical_matched=cand_evidence.canonical_skill,
            match_type="partial",
            score=PARTIAL_MATCH_SCORE,
            sources=list(cand_evidence.sources),
            explanation=(
                f"Partial phrase match for '{requested_skill}' via "
                f"'{cand_evidence.canonical_skill}' ({', '.join(cand_evidence.sources)})."
            ),
        )

    if best_related is not None:
        _, cand_evidence = best_related
        matched_term = (
            cand_evidence.raw_terms[0]
            if cand_evidence.raw_terms
            else cand_evidence.canonical_skill
        )
        return SkillMatchDetail(
            requested_skill=requested_skill,
            canonical_requested=canonical_req,
            matched_skill=matched_term,
            canonical_matched=cand_evidence.canonical_skill,
            match_type="related",
            score=RELATED_MATCH_SCORE,
            sources=list(cand_evidence.sources),
            explanation=(
                f"Curated related-skill match for '{requested_skill}' via "
                f"'{cand_evidence.canonical_skill}' ({', '.join(cand_evidence.sources)})."
            ),
        )

    return SkillMatchDetail(
        requested_skill=requested_skill,
        canonical_requested=canonical_req,
        match_type="none",
        score=0.0,
        explanation=f"No supported match found for '{requested_skill}'.",
    )
