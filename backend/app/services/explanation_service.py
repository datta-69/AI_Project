"""Backend adapter for local model feature-contribution explanations."""

from __future__ import annotations

from typing import Any

from machine_learning.src.explainability import explain_prediction
from machine_learning.src.predict import PromptClassifier


class ExplanationService:
    def explain(
        self,
        predictor: PromptClassifier,
        prompt: str,
        classification: str,
    ) -> dict[str, Any]:
        if classification not in {"safe", "malicious"}:
            raise ValueError(f"Unsupported prediction class: {classification}.")
        transformer_explainer = getattr(predictor, "explain", None)
        if callable(transformer_explainer):
            return transformer_explainer(prompt, classification)
        predicted_label = 1 if classification == "malicious" else 0
        return explain_prediction(predictor.pipeline, prompt, predicted_label)
