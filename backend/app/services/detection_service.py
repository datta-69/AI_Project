"""Prompt analysis orchestration."""

from __future__ import annotations

import time
from typing import Any

from backend.app.services.control_plane_service import sanitized_analysis
from backend.app.database.repositories import DetectionRepository
from machine_learning.src.predict import PromptClassifier


class DetectionService:
    def __init__(
        self,
        predictor: PromptClassifier,
        repository: DetectionRepository,
    ) -> None:
        self.predictor = predictor
        self.repository = repository

    def analyze(self, prompt: str, store_prompt: bool) -> dict[str, Any]:
        started = time.perf_counter()
        result = self.predictor.analyze(prompt)
        history_record = self.repository.add(result, prompt, store_prompt)
        response = sanitized_analysis(
            result,
            prompt,
            latency_ms=(time.perf_counter() - started) * 1000,
        )
        return {
            **response,
            "id": history_record["id"],
            "created_at": history_record["created_at"],
            "prompt_stored": history_record["prompt_stored"],
        }
