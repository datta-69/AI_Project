"""Redact common personal and credential-like values from UI previews."""

from __future__ import annotations

import re
from collections.abc import Mapping
from typing import Any

EMAIL_PATTERN = re.compile(r"\b[A-Z0-9._%+-]+@[A-Z0-9.-]+\.[A-Z]{2,}\b", re.IGNORECASE)
BEARER_PATTERN = re.compile(
    r"(?i)\bBearer\s+[A-Za-z0-9._~+/-]+=*"
)
API_KEY_PATTERN = re.compile(r"\bsk-[A-Za-z0-9_-]{8,}\b", re.IGNORECASE)
AWS_KEY_PATTERN = re.compile(r"\bAKIA[0-9A-Z]{16}\b", re.IGNORECASE)
SSN_PATTERN = re.compile(r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b")
CARD_PATTERN = re.compile(r"(?<!\d)(?:\d[ -]?){12,18}\d(?!\d)")


def _is_luhn_valid(value: str) -> bool:
    digits = [int(char) for char in value if char.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    checksum = 0
    parity = len(digits) % 2
    for index, digit in enumerate(digits):
        if index % 2 == parity:
            digit *= 2
            if digit > 9:
                digit -= 9
        checksum += digit
    return checksum % 10 == 0


def redact_sensitive_text(value: str) -> str:
    """Mask common PII and secret formats without changing other text."""
    redacted = BEARER_PATTERN.sub("Bearer [REDACTED_TOKEN]", value)
    redacted = EMAIL_PATTERN.sub("[REDACTED_EMAIL]", redacted)
    redacted = AWS_KEY_PATTERN.sub("[REDACTED_KEY]", redacted)
    redacted = API_KEY_PATTERN.sub("[REDACTED_KEY]", redacted)
    redacted = SSN_PATTERN.sub("[REDACTED_SSN]", redacted)
    return CARD_PATTERN.sub(
        lambda match: (
            "[REDACTED_CARD]"
            if _is_luhn_valid(match.group())
            else match.group()
        ),
        redacted,
    )


def redact_ui_payload(value: Any) -> Any:
    """Recursively redact strings in a JSON-compatible response payload."""
    if isinstance(value, str):
        return redact_sensitive_text(value)
    if isinstance(value, Mapping):
        return {key: redact_ui_payload(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [redact_ui_payload(item) for item in value]
    return value
