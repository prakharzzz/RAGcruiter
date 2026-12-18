"""Local PII detection service powered by Microsoft Presidio and spaCy."""

from functools import lru_cache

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
# occasionally misclassify as PERSON or URL entities.
_NON_PII_TECH_TERMS: frozenset[str] = frozenset(
    {
        "python",
        "java",
        "javascript",
        "typescript",
        "fastapi",
        "django",
        "flask",
        "postgresql",
        "postgres",
        "mysql",
        "mongodb",
        "redis",
        "sqlite",
        "docker",
        "kubernetes",
        "terraform",
        "ansible",
        "aws",
        "gcp",
        "azure",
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


def _build_indian_phone_recognizer() -> PatternRecognizer:
    """Create a conservative recognizer for Indian mobile numbers."""
    patterns = [
        # Explicit +91 or 91 country-code prefix followed by 10-digit mobile (6-9 start)
        Pattern(
            name="indian_mobile_with_country_code",
            regex=r"(?<!\d)(?:\+91[\s\-]?|91[\s\-])([6-9]\d{9})(?!\d)",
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
        context=["phone", "mobile", "mob", "tel", "telephone", "contact", "call", "whatsapp"],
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


def _is_false_positive(
    text: str,
    entity_type: str,
    start: int,
    end: int,
) -> bool:
    """Filter out common technical false positives without logging matched text."""
    snippet = text[start:end].strip()
    if not snippet:
        return True

    normalized = snippet.lower()
    if entity_type == "PERSON" and normalized in _NON_PII_TECH_TERMS:
        return True

    # Avoid treating dotted framework names (e.g., Node.js, Next.js) as URLs
    if entity_type == "URL" and normalized in _NON_PII_TECH_TERMS:
        return True

    return False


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
    excluded = {
        entity.upper()
        for entity in (
            excluded_entities
            if excluded_entities is not None
            else resolved_settings.pii_excluded_entities
        )
    }
    enabled_entities = [
        entity.upper()
        for entity in resolved_settings.pii_enabled_entities
        if entity.upper() not in excluded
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

    detections: list[PIIDetection] = []
    for result in results:
        if result.entity_type in excluded:
            continue
        if _is_false_positive(text, result.entity_type, result.start, result.end):
            continue
        detections.append(
            PIIDetection(
                entity_type=result.entity_type,
                start=result.start,
                end=result.end,
                score=round(float(result.score), 4),
            )
        )

    detections.sort(key=lambda item: (item.start, -item.score))
    logger.info(
        "PII detection completed: detection_count=%d entity_types=%s",
        len(detections),
        sorted({d.entity_type for d in detections}),
    )
    return detections
