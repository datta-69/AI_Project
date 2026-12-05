"""Sanitized presentation helpers for prompt analysis and history."""

from __future__ import annotations

from typing import Any, Mapping, Sequence


def risk_tier(
    decision: str,
    classification: str | None = None,
    needs_review: bool = False,
) -> str:
    if decision == "BLOCK" or classification == "malicious":
        return "HIGH"
    if decision == "REVIEW" or needs_review:
        return "MEDIUM"
    return "LOW"


def threat_category(
    reasons: Sequence[str] = (),
    *,
    classification: str | None = None,
    decision: str | None = None,
) -> str:
    reason_text = " ".join(str(reason) for reason in reasons).casefold()
    if "tool" in reason_text:
        return "Tool Policy"
    if any(token in reason_text for token in ("sensitive", "secret", "credential", "pii")):
        return "Sensitive Data"
    if any(token in reason_text for token in ("encoded", "unicode", "delimiter", "obfuscat")):
        return "Obfuscation"
    if any(
        token in reason_text
        for token in ("instruction", "prompt", "role_hijack", "injection", "jailbreak")
    ):
        return "Instruction Override"
    if decision in {"BLOCK", "REVIEW"} or classification == "malicious":
        return "Other"
    return "None"


def sanitized_analysis(
    result: Mapping[str, Any],
    prompt: str,
    *,
    latency_ms: float,
) -> dict[str, Any]:
    classification = result.get("classification")
    reasons = [
        str(finding["rule_id"])
        for finding in result.get("rule_findings", [])
        if isinstance(finding, Mapping) and isinstance(finding.get("rule_id"), str)
    ]
    if result.get("model_disagreement"):
        reasons.append("model_disagreement")
    if result.get("needs_review"):
        decision = "REVIEW"
    elif classification == "malicious":
        decision = "BLOCK"
    else:
        decision = "ALLOW"
    from backend.app.services.redaction_service import redact_sensitive_text

    preview = redact_sensitive_text(prompt)[:240]
    return {
        "decision": decision,
        "risk_tier": risk_tier(
            decision,
            classification=classification if isinstance(classification, str) else None,
            needs_review=bool(result.get("needs_review")),
        ),
        "threat_category": threat_category(
            reasons,
            classification=classification if isinstance(classification, str) else None,
            decision=decision,
        ),
        "latency_ms": round(latency_ms, 2),
        "redacted_preview": preview,
        "input_preview": preview,
    }


def sanitized_history_item(item: Mapping[str, Any]) -> dict[str, Any]:
    classification = item.get("classification")
    needs_review = bool(item.get("needs_review"))
    decision = (
        "REVIEW"
        if needs_review
        else "BLOCK"
        if classification == "malicious"
        else "ALLOW"
    )
    return {
        "id": item.get("id"),
        "created_at": item.get("created_at"),
        "decision": decision,
        "risk_tier": risk_tier(
            decision,
            classification=classification if isinstance(classification, str) else None,
            needs_review=needs_review,
        ),
        "threat_category": (
            "Other" if decision in {"BLOCK", "REVIEW"} else "None"
        ),
        "model_version": item.get("model_version"),
        "prompt_stored": bool(item.get("prompt_stored")),
    }
