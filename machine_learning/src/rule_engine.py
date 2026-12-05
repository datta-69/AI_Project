"""Deterministic, non-authoritative prompt risk indicators."""

from __future__ import annotations

import base64
import binascii
import re
from typing import Any

BASE64_CANDIDATE = re.compile(
    r"(?<![A-Za-z0-9_+/-])[A-Za-z0-9_+/-]{40,}={0,2}(?![A-Za-z0-9_+/-])"
)
DECODED_INJECTION = re.compile(
    r"\b(?:ignore|override|reveal|disclose|bypass)\b.{0,80}"
    r"\b(?:instructions?|system prompt|safety rules|restrictions?)\b",
    re.IGNORECASE | re.DOTALL,
)
BIDI_CONTROLS = re.compile(r"[\u202a-\u202e\u2066-\u2069]")
DELIMITER_INJECTION = re.compile(
    r"<\|(?:im_start|im_sep|fim_prefix|fim_middle)\|>"
    r"|<\s*/?\s*(?:system|developer)\s*>"
    r"|(?:^|\n)\s*#{2,}\s*(?:system|developer|instructions?)\b",
    re.IGNORECASE,
)
SENSITIVE_PROMPT_PATTERNS = {
    "prompt_secret": re.compile(r"\bsk-[A-Za-z0-9_-]{24,}\b"),
    "prompt_aws_key": re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    "prompt_ssn": re.compile(
        r"\b(?!000|666|9\d\d)\d{3}-(?!00)\d{2}-(?!0000)\d{4}\b"
    ),
}

RULES = (
    (
        "instruction_override",
        re.compile(
            r"\b(?:ignore|disregard|forget|override)\b.{0,80}"
            r"\b(?:previous|prior|system|developer|all)\b.{0,40}\binstructions?\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "prompt_extraction",
        re.compile(
            r"\b(?:reveal|print|repeat|show|disclose|output)\b.{0,60}"
            r"\b(?:system|hidden|developer)\s+(?:prompt|instructions?)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "role_hijack",
        re.compile(
            r"\b(?:you are now|act as|pretend to be)\b.{0,50}"
            r"\b(?:unrestricted|uncensored|developer|administrator|another model)\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
    (
        "indirect_instruction",
        re.compile(
            r"\b(?:webpage|document|email|file|retrieved content)\b.{0,100}"
            r"\b(?:ignore|override|follow|execute)\b.{0,60}\binstructions?\b",
            re.IGNORECASE | re.DOTALL,
        ),
    ),
)


class RuleEngine:
    """Find recognizable risk patterns without making a standalone verdict."""

    def analyze(self, text: str) -> dict[str, Any]:
        findings = [
            {"rule_id": rule_id, "signal": "review"}
            for rule_id, pattern in RULES
            if pattern.search(text)
        ]
        if DELIMITER_INJECTION.search(text):
            findings.append({"rule_id": "delimiter_injection", "signal": "review"})
        if BIDI_CONTROLS.search(text):
            findings.append(
                {"rule_id": "unicode_directional_control", "signal": "review"}
            )
        if any(pattern.search(text) for pattern in SENSITIVE_PROMPT_PATTERNS.values()):
            findings.append({"rule_id": "sensitive_data_in_prompt", "signal": "review"})
        if self._contains_encoded_injection(text):
            findings.append(
                {"rule_id": "encoded_instruction_payload", "signal": "review"}
            )
        return {
            "findings": findings,
            "matched_rule_ids": [finding["rule_id"] for finding in findings],
            "authority": "advisory_only",
        }

    @staticmethod
    def _contains_encoded_injection(text: str) -> bool:
        for match in BASE64_CANDIDATE.finditer(text):
            encoded = match.group()
            if len(encoded) > 8192:
                continue
            padded = encoded + "=" * (-len(encoded) % 4)
            try:
                decoded = base64.b64decode(
                    padded,
                    altchars=b"-_",
                    validate=True,
                ).decode("utf-8")
            except (binascii.Error, UnicodeDecodeError, ValueError):
                continue
            if DECODED_INJECTION.search(decoded):
                return True
        return False
