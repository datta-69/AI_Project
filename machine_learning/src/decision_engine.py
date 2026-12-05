"""Merge model, deterministic rule, and uncertainty evidence conservatively."""

from __future__ import annotations

from typing import Any, Mapping


class DecisionEngine:
    """Keep the classifier verdict authoritative and route conflicts to review."""

    def decide(
        self,
        model_result: Mapping[str, Any],
        rule_result: Mapping[str, Any],
        confidence_result: Mapping[str, Any],
    ) -> dict[str, Any]:
        findings = list(rule_result["findings"])
        rule_conflict = bool(findings) and model_result["classification"] == "safe"
        needs_review = bool(
            model_result["needs_review"]
            or confidence_result["needs_review"]
            or rule_conflict
        )
        result = dict(model_result)
        result.update(
            {
                "needs_review": needs_review,
                "review_status": "needs_review" if needs_review else "screened",
                "confidence": confidence_result["confidence"],
                "confidence_margin": confidence_result["margin"],
                "rule_findings": findings,
                "rule_authority": "advisory_only",
                "rule_model_conflict": rule_conflict,
            }
        )
        if needs_review:
            result["recommended_action"] = (
                "Treat this result as inconclusive and review the prompt manually. "
                "Rule indicators do not override the model classification."
            )
        return result
