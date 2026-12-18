"""Tests for structured logging configuration and sensitive data redaction."""

import logging

from backend.core.logging import SensitiveDataFilter, configure_logging


def test_configure_logging_sets_level() -> None:
    """configure_logging applies the requested log level."""
    configure_logging("WARNING")
    assert logging.getLogger().level == logging.WARNING

    configure_logging("INFO")
    assert logging.getLogger().level == logging.INFO


def test_sensitive_data_filter_redacts_secrets_and_emails() -> None:
    """SensitiveDataFilter masks API keys, bearer tokens, and email addresses."""
    log_filter = SensitiveDataFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Calling provider with Bearer abc123xyz api_key=sk-secret for candidate jane.doe@example.com",
        args=(),
        exc_info=None,
    )

    assert log_filter.filter(record) is True
    assert "abc123xyz" not in record.msg
    assert "sk-secret" not in record.msg
    assert "jane.doe@example.com" not in record.msg
    assert "[REDACTED]" in record.msg
    assert "[REDACTED_EMAIL]" in record.msg


def test_sensitive_data_filter_redacts_indian_phone_pan_and_aadhaar() -> None:
    """SensitiveDataFilter masks +91 phones, PANs, and context-labeled Aadhaar numbers."""
    log_filter = SensitiveDataFilter()
    record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Phone: +91 98765 43210 PAN: ABCPB1234F Aadhaar: 2345 6789 0123 metric=1234567890",
        args=(),
        exc_info=None,
    )

    assert log_filter.filter(record) is True
    assert "98765 43210" not in record.msg
    assert "ABCPB1234F" not in record.msg
    assert "2345 6789 0123" not in record.msg
    assert "[REDACTED_PHONE]" in record.msg
    assert "[REDACTED_PAN]" in record.msg
    assert "[REDACTED_AADHAAR]" in record.msg
    # Arbitrary 10-digit metric without context is preserved
    assert "metric=1234567890" in record.msg


def test_sensitive_data_filter_with_positional_and_dict_args() -> None:
    """SensitiveDataFilter redacts PII in positional and dict logging arguments."""
    log_filter = SensitiveDataFilter()

    pos_record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="User phone=%s count=%d",
        args=(9876543210, 42),
        exc_info=None,
    )
    assert log_filter.filter(pos_record) is True
    assert pos_record.getMessage() == "User phone=[REDACTED_PHONE] count=42"

    dict_record = logging.LogRecord(
        name="test",
        level=logging.INFO,
        pathname=__file__,
        lineno=1,
        msg="Contact %(phone)s metric=%(metric)d",
        args={"phone": "+91 98765 43210", "metric": 1234567890},
        exc_info=None,
    )
    assert log_filter.filter(dict_record) is True
    formatted = dict_record.getMessage()
    assert "98765 43210" not in formatted
    assert "[REDACTED_PHONE]" in formatted
    assert "metric=1234567890" in formatted
