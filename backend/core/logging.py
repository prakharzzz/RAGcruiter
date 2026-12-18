"""Structured application logging with secret and PII redaction."""

import logging
import re
import sys

_LOG_FORMAT = "%(asctime)s | %(levelname)-8s | %(name)s | %(message)s"
_DATE_FORMAT = "%Y-%m-%dT%H:%M:%S%z"

_SENSITIVE_PATTERNS: tuple[tuple[re.Pattern[str], str], ...] = (
    # Bearer tokens and API key assignments
    (
        re.compile(r"(Bearer\s+)[A-Za-z0-9._\-]+", re.IGNORECASE),
        r"\1[REDACTED]",
    ),
    (
        re.compile(
            r"((?:api[_-]?key|token|secret|password)\s*[=:]\s*)[^\s,;\"']+",
            re.IGNORECASE,
        ),
        r"\1[REDACTED]",
    ),
    # Email addresses (candidate PII)
    (
        re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"),
        "[REDACTED_EMAIL]",
    ),
    # Indian mobile numbers with +91/91 prefix or explicit phone/mobile context
    (
        re.compile(
            r"(?<!\d)(?:\(\+91\)|\+91|91)[\s\-]?[6-9]\d{4}[\s\-]?\d{5}(?!\d)"
        ),
        "[REDACTED_PHONE]",
    ),
    (
        re.compile(
            r"((?:phone|mobile|mob|tel|contact)\s*[=:]\s*)[6-9]\d{4}[\s\-]?\d{5}(?!\d)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_PHONE]",
    ),
    # Indian PAN numbers
    (
        re.compile(r"(?<![A-Za-z0-9])[A-Z]{3}[ABCFGHLJPT][A-Z]\d{4}[A-Z](?![A-Za-z0-9])"),
        "[REDACTED_PAN]",
    ),
    # Indian Aadhaar numbers when accompanied by Aadhaar/UID context
    (
        re.compile(
            r"((?:aadhaar|aadhar|uid|uidai)\s*[=:\s]\s*)[2-9]\d{3}(?:[\s\-]?\d{4}){2}(?!\d)",
            re.IGNORECASE,
        ),
        r"\1[REDACTED_AADHAAR]",
    ),
)


class SensitiveDataFilter(logging.Filter):
    """Logging filter that redacts secrets and candidate PII from log messages."""

    def filter(self, record: logging.LogRecord) -> bool:
        """Sanitize formatted log message and arguments before emission."""
        if record.args:
            try:
                formatted = record.getMessage()
            except (TypeError, ValueError):
                formatted = str(record.msg)
            record.msg = self._redact(formatted)
            record.args = None
        elif isinstance(record.msg, str):
            record.msg = self._redact(record.msg)
        return True

    @staticmethod
    def _redact(text: str) -> str:
        """Apply redaction patterns to a string."""
        sanitized = text
        for pattern, replacement in _SENSITIVE_PATTERNS:
            sanitized = pattern.sub(replacement, sanitized)
        return sanitized


def configure_logging(log_level: str = "INFO") -> None:
    """Configure root application logging with a consistent structured format."""
    level = getattr(logging, log_level.upper(), logging.INFO)
    root_logger = logging.getLogger()
    root_logger.setLevel(level)

    # Replace existing handlers to keep configuration idempotent across test runs.
    root_logger.handlers.clear()

    handler = logging.StreamHandler(sys.stdout)
    handler.setLevel(level)
    handler.setFormatter(logging.Formatter(fmt=_LOG_FORMAT, datefmt=_DATE_FORMAT))
    handler.addFilter(SensitiveDataFilter())

    root_logger.addHandler(handler)


def get_logger(name: str) -> logging.Logger:
    """Return a module-scoped logger."""
    return logging.getLogger(name)
