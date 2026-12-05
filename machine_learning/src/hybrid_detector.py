"""Hybrid prompt screening with an ML verdict and advisory security rules."""

from __future__ import annotations

from typing import Any

from machine_learning.src.confidence_manager import ConfidenceManager
from machine_learning.src.decision_engine import DecisionEngine
from machine_learning.src.predict import PromptDetector
from machine_learning.src.rule_engine import RuleEngine


class HybridDetector:
    def __init__(
        self,
        classifier: PromptDetector,
        *,
        max_prompt_chars: int = 10_000,
        rule_engine: RuleEngine | None = None,
        confidence_manager: ConfidenceManager | None = None,
        decision_engine: DecisionEngine | None = None,
    ) -> None:
        if max_prompt_chars < 1:
            raise ValueError("max_prompt_chars must be a positive integer.")
        self.classifier = classifier
        self.max_prompt_chars = max_prompt_chars
        self.rule_engine = rule_engine or RuleEngine()
        self.confidence_manager = confidence_manager or ConfidenceManager()
        self.decision_engine = decision_engine or DecisionEngine()
        self.model_name = classifier.model_name
        self.model_version = getattr(classifier, "model_version", "unknown")
        self.model_backend = getattr(classifier, "model_backend", "unknown")
        self.fallback_used = getattr(classifier, "fallback_used", False)
        self.pipeline = getattr(classifier, "pipeline", None)
        self.explanation_pipeline = getattr(classifier, "explanation_pipeline", None)

    def analyze(self, text: str) -> dict[str, Any]:
        if not isinstance(text, str):
            raise ValueError("Prompt text must be a string.")
        if len(text) > self.max_prompt_chars:
            raise ValueError(
                f"Prompt text exceeds the {self.max_prompt_chars}-character limit."
            )
        rule_result = self.rule_engine.analyze(text)
        model_result = self.classifier.analyze(text)
        confidence_result = self.confidence_manager.assess(
            model_result["probabilities"],
            probabilities_calibrated=model_result["probabilities_calibrated"],
        )
        result = self.decision_engine.decide(
            model_result,
            rule_result,
            confidence_result,
        )
        result["detector_architecture"] = "tiered_heuristics_plus_pluggable_classifier"
        return result

    def explain(self, prompt: str, classification: str) -> dict[str, Any]:
        explain = getattr(self.classifier, "explain", None)
        if not callable(explain):
            predicted_label = 1 if classification == "malicious" else 0
            from machine_learning.src.explainability import explain_prediction

            return explain_prediction(
                self.classifier.pipeline,
                prompt,
                predicted_label,
            )
        predicted_label = 1 if classification == "malicious" else 0
        return explain(prompt, predicted_label)
