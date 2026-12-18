"""PII anonymization service using Microsoft Presidio Anonymizer."""

from functools import lru_cache

from presidio_anonymizer import AnonymizerEngine
from presidio_anonymizer.entities import OperatorConfig, RecognizerResult

from backend.core.config import Settings
from backend.core.logging import get_logger
from backend.models.pii import PIIAnonymizationResult, PIIDetection
from backend.services.pii_detection_service import detect_pii

logger = get_logger(__name__)


@lru_cache(maxsize=1)
def get_anonymizer_engine() -> AnonymizerEngine:
    """Initialize and cache the Presidio AnonymizerEngine."""
    return AnonymizerEngine()


def _build_operators(detections: list[PIIDetection]) -> dict[str, OperatorConfig]:
    """Build per-entity replacement operators using [<ENTITY_TYPE>] placeholders."""
    return {
        entity_type: OperatorConfig("replace", {"new_value": f"[{entity_type}]"})
        for entity_type in {d.entity_type for d in detections}
    }


def anonymize_pii(
    text: str,
    detections: list[PIIDetection] | None = None,
    settings: Settings | None = None,
    confidence_threshold: float | None = None,
    excluded_entities: list[str] | None = None,
) -> str:
    """Replace detected PII spans in text with [<ENTITY_TYPE>] placeholders."""
    if not text or not text.strip():
        return text

    resolved_detections = (
        detections
        if detections is not None
        else detect_pii(
            text=text,
            settings=settings,
            confidence_threshold=confidence_threshold,
            excluded_entities=excluded_entities,
        )
    )

    if not resolved_detections:
        return text

    analyzer_results = [
        RecognizerResult(
            entity_type=item.entity_type,
            start=item.start,
            end=item.end,
            score=item.score,
        )
        for item in resolved_detections
    ]

    engine = get_anonymizer_engine()
    anonymized = engine.anonymize(
        text=text,
        analyzer_results=analyzer_results,
        operators=_build_operators(resolved_detections),
    )
    return anonymized.text


def process_resume_pii(
    text: str,
    settings: Settings | None = None,
    confidence_threshold: float | None = None,
    excluded_entities: list[str] | None = None,
) -> PIIAnonymizationResult:
    """Detect and anonymize PII in extracted resume text and return structured metadata."""
    original_length = len(text)
    if not text or not text.strip():
        return PIIAnonymizationResult(
            anonymized_text=text,
            detected_entity_types=[],
            detection_count=0,
            original_character_count=original_length,
            anonymized_character_count=original_length,
            status="empty_input",
        )

    detections = detect_pii(
        text=text,
        settings=settings,
        confidence_threshold=confidence_threshold,
        excluded_entities=excluded_entities,
    )

    if not detections:
        return PIIAnonymizationResult(
            anonymized_text=text,
            detected_entity_types=[],
            detection_count=0,
            original_character_count=original_length,
            anonymized_character_count=original_length,
            status="no_pii_detected",
        )

    anonymized_text = anonymize_pii(text=text, detections=detections)
    entity_types = sorted({item.entity_type for item in detections})

    logger.info(
        "Resume PII processing completed: detection_count=%d entity_types=%s original_chars=%d anonymized_chars=%d",
        len(detections),
        entity_types,
        original_length,
        len(anonymized_text),
    )

    return PIIAnonymizationResult(
        anonymized_text=anonymized_text,
        detected_entity_types=entity_types,
        detection_count=len(detections),
        original_character_count=original_length,
        anonymized_character_count=len(anonymized_text),
        status="processed",
    )
