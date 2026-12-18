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
