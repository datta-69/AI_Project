"""Conservative uncertainty assessment for binary model probabilities."""

from __future__ import annotations

import math
from typing import Any, Mapping


class ConfidenceManager:
    def __init__(
        self,
        *,
        minimum_confidence: float = 0.60,
        minimum_margin: float = 0.15,
    ) -> None:
        if not 0.5 <= minimum_confidence < 1:
            raise ValueError("minimum_confidence must be in [0.5, 1).")
        if not 0 <= minimum_margin < 1:
            raise ValueError("minimum_margin must be in [0, 1).")
        self.minimum_confidence = minimum_confidence
        self.minimum_margin = minimum_margin

    def assess(
        self,
        probabilities: Mapping[str, float],
        *,
        probabilities_calibrated: bool,
    ) -> dict[str, Any]:
        safe = float(probabilities["safe"])
        malicious = float(probabilities["malicious"])
        values = (safe, malicious)
        total = safe + malicious
        if (
            any(not math.isfinite(value) or value < 0 or value > 1 for value in values)
            or abs(total - 1.0) > 1e-6
        ):
            raise ValueError("Expected finite binary probabilities summing to one.")
        confidence = max(values)
        margin = abs(safe - malicious)
        needs_review = (
            confidence < self.minimum_confidence
            or margin < self.minimum_margin
        )
        return {
            "confidence": confidence,
            "margin": margin,
            "needs_review": needs_review,
            "calibrated": bool(probabilities_calibrated),
        }
