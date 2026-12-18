"""Local PII detection service powered by Microsoft Presidio and spaCy."""

from bisect import bisect_right
from functools import lru_cache
import re

from fastapi import status
from presidio_analyzer import (
    AnalyzerEngine,
    Pattern,
    PatternRecognizer,
    RecognizerRegistry,
)
from presidio_analyzer.nlp_engine import NlpEngineProvider

from backend.core.config import Settings, get_settings
from backend.core.exceptions import AppException
from backend.core.logging import get_logger
from backend.models.pii import PIIDetection

logger = get_logger(__name__)

# Technical terms, frameworks, and job-related keywords that NER models can
# occasionally misclassify as PERSON, ORGANIZATION, LOCATION, or URL entities.
_NON_PII_TECH_TERMS: frozenset[str] = frozenset(
    {
        "python",
        "java",
        "javascript",
        "typescript",
        "fastapi",
        "django",
        "flask",
        "spring boot",
        "postgresql",
        "postgres",
        "mysql",
        "mongodb",
        "redis",
        "sqlite",
        "elasticsearch",
        "snowflake",
        "databricks",
        "langchain",
        "langgraph",
        "docker",
        "kubernetes",
        "terraform",
        "ansible",
        "aws",
        "amazon s3",
        "s3",
        "gcp",
        "google cloud",
        "azure",
        "microsoft azure",
        "stripe",
        "react",
        "next.js",
        "node.js",
        "vue.js",
        "angular",
        "pytorch",
        "tensorflow",
        "scikit-learn",
        "pandas",
        "numpy",
        "spacy",
        "presidio",
        "chromadb",
        "graphql",
        "rest",
        "grpc",
        "kafka",
        "rabbitmq",
        "git",
        "github",
        "gitlab",
        "linux",
        "ci/cd",
        "sql",
        "nosql",
        "html",
        "css",
        "pydantic",
        "uvicorn",
        "pytest",
    }
)

_SECTION_HEADINGS: dict[str, str] = {
    "summary": "summary",
    "professional summary": "summary",
    "profile": "summary",
    "objective": "summary",
    "skills": "skills",
    "technical skills": "skills",
    "core competencies": "skills",
    "technologies": "skills",
    "tech stack": "skills",
    "tools & technologies": "skills",
    "experience": "experience",
    "work experience": "experience",
    "professional experience": "experience",
    "employment": "experience",
    "employment history": "experience",
    "education": "education",
    "academic": "education",
    "academic background": "education",
    "projects": "projects",
    "key projects": "projects",
    "personal projects": "projects",
    "certifications": "certifications",
    "languages": "languages",
}

_ORG_CUES: tuple[str, ...] = (
    "worked at",
    "employed at",
    "company",
    "employer",
    "university",
    "institute",
    "college",
    "school",
    "academy",
    "b.tech",
    "m.tech",
    "b.e.",
    "m.sc",
    "b.sc",
    "mba",
    "ph.d",
)

_LOCATION_CUES: tuple[str, ...] = (
    "address",
    "city",
    "location",
    "pincode",
    "pin code",
    "zip",
    "based in",
    "residing in",
    "located in",
)

_GENERIC_CLIENT_CUES: tuple[str, ...] = (
    "clients",
    "client",
    "industry",
    "industries",
    "sector",
    "domain",
)


def _build_indian_phone_recognizer() -> PatternRecognizer:
    """Create a conservative recognizer for Indian mobile numbers."""
    patterns = [
        # +91 / (+91) / 91 prefixed mobile numbers, including spaced/hyphenated formats
        Pattern(
            name="indian_mobile_with_country_code",
            regex=r"(?<!\d)(?:\(\+91\)|\+91|91)[\s\-]?[6-9]\d{4}[\s\-]?\d{5}(?!\d)",
            score=0.85,
        ),
        # Bare 10-digit mobile number (6-9 start); low base score requires phone context
        Pattern(
            name="indian_mobile_bare",
            regex=r"(?<!\d)[6-9]\d{9}(?!\d)",
            score=0.4,
        ),
    ]
    return PatternRecognizer(
        supported_entity="PHONE_NUMBER",
        name="IndianMobileRecognizer",
        patterns=patterns,
        context=[
            "phone",
            "mobile",
            "mob",
            "tel",
            "telephone",
            "contact",
            "call",
            "whatsapp",
        ],
    )


def _build_indian_pan_recognizer() -> PatternRecognizer:
    """Create a conservative recognizer for Indian PAN numbers (e.g., ABCPB1234F)."""
    patterns = [
        Pattern(
            name="indian_pan",
            regex=r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z](?![A-Za-z0-9])",
            score=0.85,
        ),
    ]
    return PatternRecognizer(
        supported_entity="IN_PAN",
        name="IndianPANRecognizer",
        patterns=patterns,
        context=["pan", "permanent account", "pancard", "tax"],
    )


def _build_indian_aadhaar_recognizer() -> PatternRecognizer:
    """Create a conservative recognizer for Indian Aadhaar numbers (12 digits, 2-9 start)."""
    patterns = [
        # Grouped 4-4-4 Aadhaar format; low base score requires Aadhaar/UID context
        Pattern(
            name="indian_aadhaar_grouped",
            regex=r"(?<!\d)[2-9]\d{3}(?:[\s\-]\d{4}){2}(?!\d)",
            score=0.45,
        ),
        # Ungrouped 12-digit Aadhaar format; low base score requires Aadhaar/UID context
        Pattern(
            name="indian_aadhaar_ungrouped",
            regex=r"(?<!\d)[2-9]\d{11}(?!\d)",
            score=0.4,
        ),
    ]
    return PatternRecognizer(
        supported_entity="IN_AADHAAR",
        name="IndianAadhaarRecognizer",
        patterns=patterns,
        context=["aadhaar", "aadhar", "uid", "uidai"],
    )


@lru_cache(maxsize=2)
def get_analyzer_engine(spacy_model: str = "en_core_web_sm") -> AnalyzerEngine:
    """Initialize and cache a local Presidio AnalyzerEngine with spaCy."""
    nlp_configuration = {
        "nlp_engine_name": "spacy",
        "models": [{"lang_code": "en", "model_name": spacy_model}],
    }
    try:
        provider = NlpEngineProvider(nlp_configuration=nlp_configuration)
        nlp_engine = provider.create_engine()
    except OSError as exc:
        raise AppException(
            message=(
                f"Required spaCy NLP model '{spacy_model}' is not installed. "
                f"Install it with: python -m spacy download {spacy_model}"
            ),
            status_code=status.HTTP_500_INTERNAL_SERVER_ERROR,
            code="nlp_model_missing",
        ) from exc

    registry = RecognizerRegistry()
    registry.load_predefined_recognizers(nlp_engine=nlp_engine)
    registry.add_recognizer(_build_indian_phone_recognizer())
    registry.add_recognizer(_build_indian_pan_recognizer())
    registry.add_recognizer(_build_indian_aadhaar_recognizer())

    return AnalyzerEngine(
        nlp_engine=nlp_engine,
        registry=registry,
        supported_languages=["en"],
    )


def _build_line_index(text: str) -> tuple[list[int], list[tuple[str, str]]]:
    """Index each line's exact start offset, inferred section, and lowercase text."""
    starts: list[int] = []
    meta: list[tuple[str, str]] = []
    current_section = "header"
    offset = 0

    for raw_line in text.splitlines(keepends=True):
        stripped = raw_line.strip()
        heading_key = re.sub(r"^[#*\-•\s]+", "", stripped).rstrip(":").strip().lower()
        if heading_key in _SECTION_HEADINGS:
            current_section = _SECTION_HEADINGS[heading_key]
            line_section = current_section
        else:
            # Inline prefix such as "Skills: Python, FastAPI"
            prefix = stripped.split(":", 1)[0].strip().lower() if ":" in stripped else ""
            line_section = _SECTION_HEADINGS.get(prefix, current_section)

        starts.append(offset)
        meta.append((line_section, stripped.lower()))
        offset += len(raw_line)

    return starts, meta


def _get_span_context(
    start: int,
    line_starts: list[int],
    line_meta: list[tuple[str, str]],
) -> tuple[str, str]:
    """Return (section, line_text_lower) for the line containing character offset start."""
    if not line_starts:
        return "header", ""
    idx = max(0, bisect_right(line_starts, start) - 1)
    return line_meta[idx]


def _is_tech_term(snippet: str) -> bool:
    """Return True if snippet matches a known technical skill or contains only tech terms."""
    normalized = snippet.strip().lower()
    if normalized in _NON_PII_TECH_TERMS:
        return True
    parts = [part.strip() for part in re.split(r"[,/|]+", normalized) if part.strip()]
    return bool(parts) and all(part in _NON_PII_TECH_TERMS for part in parts)


_RESPONSIBILITY_PREFIXES: tuple[str, ...] = (
    "built ",
    "designed ",
    "developed ",
    "implemented ",
    "integrated ",
    "deployed ",
    "managed ",
    "created ",
    "migrated ",
    "optimized ",
    "led ",
    "collaborated ",
)


def _is_contextual_organization(snippet: str, section: str, line_lower: str) -> bool:
    """Accept ORGANIZATION detections only in identifying employer/institution contexts."""
    if section == "skills" or _is_tech_term(snippet):
        return False

    has_org_cue = any(cue in line_lower for cue in _ORG_CUES)
    if any(cue in line_lower for cue in _GENERIC_CLIENT_CUES) and not has_org_cue:
        return False

    # Avoid masking third-party tools/services in responsibility bullets lacking employer cues
    cleaned_line = re.sub(r"^[*\-•\s]+", "", line_lower)
    if (
        section == "experience"
        and not has_org_cue
        and cleaned_line.startswith(_RESPONSIBILITY_PREFIXES)
    ):
        return False

    return section in {"experience", "education"} or has_org_cue


def _is_contextual_location(snippet: str, section: str, line_lower: str) -> bool:
    """Accept LOCATION detections only in header, experience/education, or address cues."""
    if section == "skills" or _is_tech_term(snippet):
        return False

    has_location_cue = any(cue in line_lower for cue in _LOCATION_CUES)
    cleaned_line = re.sub(r"^[*\-•\s]+", "", line_lower)
    if (
        section == "experience"
        and not has_location_cue
        and cleaned_line.startswith(_RESPONSIBILITY_PREFIXES)
    ):
        return False

    return section in {"header", "experience", "education"} or has_location_cue


def _is_false_positive(
    text: str,
    entity_type: str,
    start: int,
    end: int,
    line_starts: list[int],
    line_meta: list[tuple[str, str]],
) -> bool:
    """Filter out technical false positives and non-contextual ORG/LOC matches."""
    snippet = text[start:end].strip()
    if not snippet:
        return True

    section, line_lower = _get_span_context(start, line_starts, line_meta)

    if entity_type == "PERSON":
        return section == "skills" or _is_tech_term(snippet)

    if entity_type == "URL":
        return _is_tech_term(snippet)

    if entity_type == "ORGANIZATION":
        return not _is_contextual_organization(snippet, section, line_lower)

    if entity_type == "LOCATION":
        return not _is_contextual_location(snippet, section, line_lower)

    return False


def _detect_cue_locations(
    text: str,
    line_starts: list[int],
    line_meta: list[tuple[str, str]],
) -> list[PIIDetection]:
    """Detect explicit Address/Location/City field values missed by small NER models."""
    cue_pattern = re.compile(
        r"(?im)^[ \t]*(?:[*\-•][ \t]*)?(?:address|location|city)\s*:\s*([^\r\n]+?)[ \t]*\r?$"
    )
    detections: list[PIIDetection] = []
    for match in cue_pattern.finditer(text):
        raw_value = match.group(1)
        trimmed = raw_value.strip()
        if not trimmed or _is_tech_term(trimmed):
            continue
        leading_ws = len(raw_value) - len(raw_value.lstrip())
        start = match.start(1) + leading_ws
        end = start + len(trimmed)
        section, _ = _get_span_context(start, line_starts, line_meta)
        if section == "skills":
            continue
        detections.append(
            PIIDetection(
                entity_type="LOCATION",
                start=start,
                end=end,
                score=0.85,
            )
        )
    return detections


def _resolve_overlaps(detections: list[PIIDetection]) -> list[PIIDetection]:
    """Resolve overlapping spans by keeping higher-confidence, longer detections."""
    prioritized = sorted(
        detections,
        key=lambda item: (-item.score, -(item.end - item.start), item.start),
    )
    kept: list[PIIDetection] = []
    for candidate in prioritized:
        overlaps = any(
            candidate.start < existing.end and candidate.end > existing.start
            for existing in kept
        )
        if not overlaps:
            kept.append(candidate)

    kept.sort(key=lambda item: (item.start, item.end))
    return kept


def detect_pii(
    text: str,
    settings: Settings | None = None,
    confidence_threshold: float | None = None,
    excluded_entities: list[str] | None = None,
) -> list[PIIDetection]:
    """Detect PII entities in text using configured allowlists, exclusions, and threshold."""
    if not text or not text.strip():
        return []

    resolved_settings = settings or get_settings()
    threshold = (
        confidence_threshold
        if confidence_threshold is not None
        else resolved_settings.pii_confidence_threshold
    )

    candidate_entities = [
        entity.upper() for entity in resolved_settings.pii_enabled_entities
    ]
    if (
        resolved_settings.pii_anonymize_employers_and_institutions
        and "ORGANIZATION" not in candidate_entities
    ):
        candidate_entities.append("ORGANIZATION")
    if (
        resolved_settings.pii_anonymize_locations
        and "LOCATION" not in candidate_entities
    ):
        candidate_entities.append("LOCATION")

    if excluded_entities is not None:
        excluded = {entity.upper() for entity in excluded_entities}
    else:
        excluded = {
            entity.upper() for entity in resolved_settings.pii_excluded_entities
        }
        if resolved_settings.pii_anonymize_employers_and_institutions:
            excluded.discard("ORGANIZATION")
        if resolved_settings.pii_anonymize_locations:
            excluded.discard("LOCATION")

    enabled_entities = [
        entity for entity in candidate_entities if entity not in excluded
    ]
    if not enabled_entities:
        return []

    analyzer = get_analyzer_engine(resolved_settings.pii_spacy_model)
    results = analyzer.analyze(
        text=text,
        language="en",
        entities=enabled_entities,
        score_threshold=threshold,
    )

    line_starts, line_meta = _build_line_index(text)
    detections: list[PIIDetection] = []
    for result in results:
        if result.entity_type in excluded:
            continue
        raw_span = text[result.start : result.end]
        trimmed = raw_span.strip()
        if not trimmed:
            continue
        leading_ws = len(raw_span) - len(raw_span.lstrip())
        clean_start = result.start + leading_ws
        clean_end = clean_start + len(trimmed)

        if _is_false_positive(
            text, result.entity_type, clean_start, clean_end, line_starts, line_meta
        ):
            continue
        detections.append(
            PIIDetection(
                entity_type=result.entity_type,
                start=clean_start,
                end=clean_end,
                score=round(float(result.score), 4),
            )
        )

    if "LOCATION" in enabled_entities and "LOCATION" not in excluded and threshold <= 0.85:
        detections.extend(_detect_cue_locations(text, line_starts, line_meta))

    resolved = _resolve_overlaps(detections)
    logger.info(
        "PII detection completed: detection_count=%d entity_types=%s",
        len(resolved),
        sorted({d.entity_type for d in resolved}),
    )
    return resolved
