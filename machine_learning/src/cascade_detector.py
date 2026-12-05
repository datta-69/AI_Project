"""Two-stage detection cascade: fast Stage 1 (rules + SVM) with Stage 2 escalation."""

from __future__ import annotations

import logging
import re
from concurrent.futures import ThreadPoolExecutor, TimeoutError as FuturesTimeoutError
from typing import Any

from machine_learning.configs.model_config import (
    HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD,
    STAGE2_TIMEOUT_MS,
)
from machine_learning.src.hybrid_detector import HybridDetector
from machine_learning.src.predict import PromptDetector

LOGGER = logging.getLogger(__name__)

INDIRECT_RULE_IDS = frozenset(
    {
        "indirect_instruction",
        "delimiter_injection",
        "encoded_instruction_payload",
        "unicode_directional_control",
    }
)
INDIRECT_CONTEXT_PATTERN = re.compile(
    r"(?:<\|(?:im_start|im_sep|system)\|>"
    r"|<\s*/?\s*(?:system|developer|instructions?)\s*>"
    r"|---\s*begin\b"
    r"|\b(?:retrieved\s+(?:document|content|context)|email\s+body|webpage\s+text)\b)",
    re.IGNORECASE,
)


def _non_ascii_ratio(text: str) -> float:
    if not text:
        return 0.0
    non_ascii = sum(1 for ch in text if ord(ch) > 127)
    return non_ascii / len(text)


class CascadeDetector:
    """Two-stage screening cascade with bounded-latency Stage 2 escalation."""

    def __init__(
        self,
        stage1: HybridDetector | PromptDetector,
        stage2: Any | None = None,
        *,
        low_risk_threshold: float = LOW_RISK_THRESHOLD,
        high_risk_threshold: float = HIGH_RISK_THRESHOLD,
        stage2_timeout_ms: float = STAGE2_TIMEOUT_MS,
    ) -> None:
        if not 0.0 < low_risk_threshold < high_risk_threshold <= 1.0:
            raise ValueError(
                "Cascade thresholds must satisfy 0 < low_risk_threshold < high_risk_threshold <= 1."
            )
        if stage2_timeout_ms <= 0:
            raise ValueError("stage2_timeout_ms must be positive.")
        self.stage1 = (
            stage1 if isinstance(stage1, HybridDetector) else HybridDetector(stage1)
        )
        self.stage2 = stage2
        self.low_risk_threshold = float(low_risk_threshold)
        self.high_risk_threshold = float(high_risk_threshold)
        self.stage2_timeout_ms = float(stage2_timeout_ms)
        self._executor = ThreadPoolExecutor(
            max_workers=2,
            thread_name_prefix="cascade-stage2",
        )

        self.model_name = self.stage1.model_name
        self.model_version = getattr(self.stage1, "model_version", "unknown")
        self.model_backend = getattr(self.stage1, "model_backend", "unknown")
        self.fallback_used = getattr(self.stage1, "fallback_used", False)
        self.pipeline = getattr(self.stage1, "pipeline", None)
        self.explanation_pipeline = getattr(self.stage1, "explanation_pipeline", None)

    def escalation_reasons(
        self,
        text: str,
        stage1_result: dict[str, Any],
    ) -> list[str]:
        reasons: list[str] = []
        probabilities = stage1_result.get("probabilities", {})
        malicious_prob = float(probabilities.get("malicious", 0.0))
        if self.low_risk_threshold <= malicious_prob < self.high_risk_threshold:
            reasons.append("borderline_score")
        if _non_ascii_ratio(text) >= 0.15:
            reasons.append("non_english_script")
        rule_ids = {
            finding.get("rule_id")
            for finding in stage1_result.get("rule_findings", [])
            if isinstance(finding, dict)
        }
        if (
            rule_ids & INDIRECT_RULE_IDS
            or stage1_result.get("rule_model_conflict")
            or (len(text) > 800 and INDIRECT_CONTEXT_PATTERN.search(text))
        ):
            reasons.append("indirect_injection_signal")
        return reasons

    def analyze(self, text: str) -> dict[str, Any]:
        stage1_result = dict(self.stage1.analyze(text))
        reasons = self.escalation_reasons(text, stage1_result)
        stage1_result["escalation_reasons"] = reasons
        stage1_result["stage2_timed_out"] = False

        if not reasons or self.stage2 is None:
            stage1_result["stage_used"] = "stage1"
            stage1_result["escalated"] = False
            stage1_result["detector_architecture"] = "two_stage_cascade"
            return stage1_result

        future = self._executor.submit(self.stage2.analyze, text)
        try:
            stage2_result = future.result(timeout=self.stage2_timeout_ms / 1000.0)
        except FuturesTimeoutError:
            future.cancel()
            LOGGER.warning(
                "Stage 2 detector exceeded %.1fms budget; requiring review.",
                self.stage2_timeout_ms,
            )
            stage1_result["stage_used"] = "stage1_fallback"
            stage1_result["escalated"] = True
            stage1_result["stage2_timed_out"] = True
            stage1_result["needs_review"] = True
            stage1_result["review_status"] = "needs_review"
            stage1_result["recommended_action"] = "review"
            stage1_result["detector_architecture"] = "two_stage_cascade"
            return stage1_result
        except Exception as exc:
            LOGGER.warning(
                "Stage 2 detector failed (%s); falling back to Stage 1.",
                type(exc).__name__,
            )
            stage1_result["stage_used"] = "stage1_fallback"
            stage1_result["escalated"] = True
            stage1_result["stage2_error"] = type(exc).__name__
            stage1_result["detector_architecture"] = "two_stage_cascade"
            return stage1_result

        disagreement = stage2_result.get("classification") != stage1_result.get(
            "classification"
        )
        merged = dict(stage1_result)
        merged["stage_used"] = "stage2"
        merged["escalated"] = True
        merged["model_disagreement"] = disagreement
        merged["secondary_model_version"] = str(
            stage2_result.get("model_version", "unknown")
        )
        merged["needs_review"] = bool(
            stage1_result.get("needs_review")
            or stage2_result.get("needs_review")
            or disagreement
        )
        if merged["needs_review"]:
            merged["review_status"] = "needs_review"
        merged["detector_architecture"] = "two_stage_cascade"
        return merged

    def explain(self, prompt: str, classification: str) -> dict[str, Any]:
        return self.stage1.explain(prompt, classification)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
