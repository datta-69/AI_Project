"""Prediction service using the serialized TF-IDF classifier pipeline."""

from __future__ import annotations

from typing import Any, Protocol

import numpy as np
from sklearn.pipeline import Pipeline

from machine_learning.configs.model_config import LOW_CONFIDENCE_THRESHOLD
from machine_learning.src.explainability import _explanation_pipeline
from machine_learning.src.preprocessing import normalize_prompt

UNCERTAIN_ACTION = (
    "Treat this result as inconclusive and review the prompt manually. "
    "The displayed model probability is not calibrated confidence."
)

SECURITY_ACTIONS = {
    "safe": (
        "Continue to apply normal application safeguards. This screening "
        "result is not a security guarantee."
    ),
    "malicious": (
        "Treat as suspicious, review in context, and do not execute it as an "
        "instruction without an independent security decision."
    ),
}


class PromptDetector(Protocol):
    model_name: str
    model_version: str

    def analyze(self, text: str) -> dict[str, Any]: ...


class PromptClassifier:
    """Wrap a fitted model pipeline and expose a stable prediction response."""

    def __init__(
        self,
        pipeline: Any,
        model_name: str,
        *,
        model_version: str = "legacy",
        decision_threshold: float = 0.5,
        calibrated: bool = False,
        apply_decision_threshold: bool = False,
        fallback_used: bool = False,
        fallback_reason: str | None = None,
        model_backend: str = "classical",
    ) -> None:
        if not hasattr(pipeline, "predict_proba"):
            raise ValueError("The loaded model must support predict_proba.")
        if not 0.0 < decision_threshold <= 1.0:
            raise ValueError("decision_threshold must be greater than 0 and at most 1.")
        classes = set(getattr(pipeline, "classes_", ()))
        if not classes and hasattr(pipeline, "named_steps"):
            classifier = pipeline.named_steps.get("classifier")
            classes = set(getattr(classifier, "classes_", ()))
        if classes != {0, 1}:
            raise ValueError("The loaded model must use labels 0=safe and 1=malicious.")
        self.pipeline = pipeline
        self.explanation_pipeline = _explanation_pipeline(pipeline)
        self.model_name = model_name
        self.model_version = model_version
        self.decision_threshold = decision_threshold
        self.calibrated = calibrated
        self.apply_decision_threshold = apply_decision_threshold
        self.fallback_used = fallback_used
        self.fallback_reason = fallback_reason
        self.model_backend = model_backend

    def analyze(self, text: str) -> dict[str, Any]:
        text = normalize_prompt(text)
        if not text:
            raise ValueError("Prompt text cannot be empty.")
        raw_probabilities = self.pipeline.predict_proba([text])[0]
        classes = self.pipeline.classes_
        probabilities = {
            "safe" if int(label) == 0 else "malicious": float(probability)
            for label, probability in zip(classes, raw_probabilities, strict=True)
        }
        probability_total = float(np.sum(raw_probabilities))
        if (
            not np.all(np.isfinite(raw_probabilities))
            or np.any(raw_probabilities < 0)
            or not np.isfinite(probability_total)
            or abs(probability_total - 1.0) > 1e-6
        ):
            raise ValueError("Model returned invalid class probabilities.")

        if self.calibrated or self.apply_decision_threshold:
            predicted_label = int(
                probabilities["malicious"] >= self.decision_threshold
            )
        else:
            predicted_label = int(self.pipeline.predict([text])[0])
        classification = "malicious" if predicted_label == 1 else "safe"
        confidence = probabilities[classification]
        needs_review = confidence < LOW_CONFIDENCE_THRESHOLD
        result = {
            "classification": classification,
            "threat_category": (
                "unspecified_malicious" if predicted_label == 1 else "safe"
            ),
            "confidence": confidence,
            "needs_review": needs_review,
            "review_status": "needs_review" if needs_review else "screened",
            "review_threshold": LOW_CONFIDENCE_THRESHOLD,
            "decision_threshold": (
                self.decision_threshold
                if self.calibrated or self.apply_decision_threshold
                else None
            ),
            "probabilities": probabilities,
            "recommended_action": (
                UNCERTAIN_ACTION if needs_review else SECURITY_ACTIONS[classification]
            ),
            "model_used": self.model_name,
            "model_version": self.model_version,
            "probabilities_calibrated": self.calibrated,
            "fallback_used": self.fallback_used,
            "model_backend": self.model_backend,
        }
        if self.fallback_reason:
            result["fallback_reason"] = self.fallback_reason
        return result
