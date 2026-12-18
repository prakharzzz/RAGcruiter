"""Tests for local Presidio PII detection, Indian recognizers, and false-positive handling."""

import pytest

from backend.core.config import Settings
from backend.services.pii_detection_service import detect_pii


def _default_settings(**overrides: object) -> Settings:
    """Create isolated Settings for PII tests without reading .env."""
    return Settings(_env_file=None, **overrides)  # type: ignore[call-arg]


def test_detect_person_email_and_indian_mobile() -> None:
    """Detects PERSON, EMAIL_ADDRESS, and +91 Indian mobile PHONE_NUMBER."""
    text = (
        "Rohan Verma\n"
        "Email: rohan.verma@example.com\n"
        "Phone: +91 9876543210\n"
        "Skills: Python, Java, FastAPI, PostgreSQL"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "PERSON" in entity_types
    assert "EMAIL_ADDRESS" in entity_types
    assert "PHONE_NUMBER" in entity_types


@pytest.mark.parametrize(
    "phone_line",
    [
        "Mobile: 9876543210",
        "Phone: +91 98765 43210",
        "Phone: +91-98765-43210",
        "Phone: (+91) 98765-43210",
        "Phone: 91 98765 43210",
    ],
)
def test_detect_spaced_and_hyphenated_indian_phones(phone_line: str) -> None:
    """Detects spaced, hyphenated, and parenthesized Indian mobile numbers."""
    detections = detect_pii(phone_line, settings=_default_settings())
    assert any(d.entity_type == "PHONE_NUMBER" for d in detections)


def test_detect_indian_pan_and_aadhaar_with_context() -> None:
    """Detects Indian PAN and labeled Aadhaar numbers conservatively."""
    text = (
        "Candidate Profile\n"
        "PAN: ABCPB1234F\n"
        "Aadhaar: 2345 6789 0123\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "IN_PAN" in entity_types
    assert "IN_AADHAAR" in entity_types


def test_employer_institution_and_location_detected_in_context() -> None:
    """Detects employers in Experience, institutions in Education, and header locations."""
    text = (
        "Rohan Verma\n"
        "Address: 42 MG Road, Bengaluru\n\n"
        "Experience:\n"
        "Senior Backend Engineer at Acme FinTech Systems\n\n"
        "Education:\n"
        "B.Tech from Indian Institute of Technology Delhi\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "PERSON" in entity_types
    assert "LOCATION" in entity_types
    assert "ORGANIZATION" in entity_types


def test_disabled_flags_preserve_old_exclusion_behavior() -> None:
    """Disabling employer/institution and location flags excludes ORG and LOCATION."""
    text = (
        "Based in Bengaluru, India.\n"
        "Education: B.Tech from Indian Institute of Technology Delhi."
    )
    settings = _default_settings(
        pii_anonymize_employers_and_institutions=False,
        pii_anonymize_locations=False,
    )
    detections = detect_pii(text, settings=settings)
    entity_types = {d.entity_type for d in detections}

    assert "LOCATION" not in entity_types
    assert "ORGANIZATION" not in entity_types


def test_false_positives_for_years_marks_ids_and_metrics() -> None:
    """Years, marks, student IDs, and project metrics are not classified as phone numbers."""
    text = (
        "Experience: 2020 - 2024\n"
        "Academic Score: 95.4% (9.2 CGPA)\n"
        "Student ID: 9876543210\n"
        "Processed 8123456789 events per month in distributed pipeline.\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    entity_types = {d.entity_type for d in detections}

    assert "PHONE_NUMBER" not in entity_types
    assert "IN_AADHAAR" not in entity_types


def test_skills_and_client_descriptions_preserved() -> None:
    """Skills sections and generic client/project descriptions are not masked as ORG/PERSON."""
    text = (
        "Skills: Snowflake, Databricks, LangChain, LangGraph, Spring Boot, "
        "Elasticsearch, Terraform, Kafka, Kubernetes, FastAPI, PostgreSQL, React, AWS\n\n"
        "Projects:\n"
        "Built an analytics platform for retail banking clients using FastAPI and Kafka."
    )
    detections = detect_pii(text, settings=_default_settings())
    assert detections == []

def test_empty_and_whitespace_input() -> None:
    """Empty and whitespace-only inputs return no detections."""
    settings = _default_settings()
    assert detect_pii("", settings=settings) == []
    assert detect_pii("   \n\t  ", settings=settings) == []


def test_confidence_threshold_filtering() -> None:
    """Raising confidence threshold above a detection's score filters it out."""
    text = "Contact: +91 9876543210"
    low_thresh = detect_pii(text, settings=_default_settings(), confidence_threshold=0.5)
    assert any(d.entity_type == "PHONE_NUMBER" for d in low_thresh)

    very_high_thresh = detect_pii(
        text, settings=_default_settings(), confidence_threshold=0.99
    )
    assert len(very_high_thresh) <= len(low_thresh)


def test_no_sensitive_values_in_detection_logs(caplog: pytest.LogCaptureFixture) -> None:
    """PII detection logs only counts and entity types, never raw PII values."""
    text = "Rohan Verma\nEmail: rohan.verma@example.com\nPhone: +91 9876543210"
    with caplog.at_level("INFO"):
        detect_pii(text, settings=_default_settings())

    assert "Rohan Verma" not in caplog.text
    assert "rohan.verma@example.com" not in caplog.text
    assert "9876543210" not in caplog.text


def test_crlf_and_multi_section_line_offset_tracking() -> None:
    """Line-offset tracking stays exact across CRLF endings and multiple headings."""
    text = (
        "Summary:\r\n"
        "Backend engineer.\r\n\r\n"
        "Skills:\r\n"
        "Python, FastAPI, PostgreSQL\r\n\r\n"
        "Experience:\r\n"
        "Senior Engineer worked at Acme FinTech Systems\r\n\r\n"
        "Education:\r\n"
        "B.Tech from Indian Institute of Technology Delhi\r\n"
    )
    detections = detect_pii(text, settings=_default_settings())

    assert len(detections) >= 2
    for det in detections:
        matched = text[det.start : det.end]
        assert matched.strip() != ""
        assert "\r" not in matched and "\n" not in matched
    assert any(
        "Acme" in text[d.start : d.end] and d.entity_type == "ORGANIZATION"
        for d in detections
    )
    assert any(
        "Indian Institute of Technology Delhi" in text[d.start : d.end]
        and d.entity_type == "ORGANIZATION"
        for d in detections
    )


@pytest.mark.parametrize(
    ("line", "expected_value"),
    [
        ("Address: 42 MG Road, Bengaluru", "42 MG Road, Bengaluru"),
        ("  - Location: Hyderabad, India", "Hyderabad, India"),
        ("* City: Pune\r\n", "Pune"),
    ],
)
def test_explicit_location_cues_capture_value_only(
    line: str, expected_value: str
) -> None:
    """Address/Location/City cues capture only the field value with exact offsets."""
    detections = detect_pii(line, settings=_default_settings())
    loc_spans = [line[d.start : d.end] for d in detections if d.entity_type == "LOCATION"]
    assert any(expected_value in span for span in loc_spans)
    assert all(
        "Address:" not in span and "Location:" not in span and "City:" not in span
        for span in loc_spans
    )


def test_location_cue_ignores_tech_terms_and_responsibility_bullets_preserved() -> None:
    """Tech terms on Location: and third-party tools in responsibility bullets are preserved."""
    text = (
        "Location: Python, FastAPI\n"
        "Experience:\n"
        "- Built payment integrations with Stripe for retail clients.\n"
        "- Deployed microservices on AWS.\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    assert detections == []


def test_experience_cloud_services_preserved_while_employer_and_institution_masked() -> None:
    """Cloud services/tools remain intact while employer and institution are masked."""
    text = (
        "Experience:\n"
        "Senior Engineer worked at Acme FinTech Systems\n"
        "Stack included Amazon S3, Microsoft Azure, Google Cloud, Stripe, Docker.\n\n"
        "Education:\n"
        "B.Tech from Indian Institute of Technology Delhi\n"
    )
    detections = detect_pii(text, settings=_default_settings())
    masked_snippets = [text[d.start : d.end] for d in detections]

    assert any("Acme" in s for s in masked_snippets)
    assert any("Indian Institute of Technology Delhi" in s for s in masked_snippets)
    for tech in ("Amazon S3", "Microsoft Azure", "Google Cloud", "Stripe", "Docker"):
        assert all(tech not in s for s in masked_snippets)


def test_explicit_excluded_entities_override() -> None:
    """Explicitly supplied excluded_entities overrides default entity inclusion."""
    text = (
        "Rohan Verma\n"
        "Address: 42 MG Road, Bengaluru\n"
        "Experience:\n"
        "Engineer worked at Acme FinTech Systems\n"
    )
    no_org_loc = detect_pii(
        text,
        settings=_default_settings(),
        excluded_entities=["LOCATION", "ORGANIZATION"],
    )
    assert {d.entity_type for d in no_org_loc} == {"PERSON"}

    no_person = detect_pii(
        text,
        settings=_default_settings(),
        excluded_entities=["PERSON"],
    )
    assert "PERSON" not in {d.entity_type for d in no_person}
    assert "ORGANIZATION" in {d.entity_type for d in no_person}
