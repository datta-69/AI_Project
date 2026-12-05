"""Database-backed dashboard statistics and model evaluation data."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from backend.app.database.repositories import DetectionRepository


class AnalyticsService:
    def __init__(
        self,
        repository: DetectionRepository,
        model_name: str,
        performance_report_path: Path,
        *,
        model_version: str = "unknown",
        model_backend: str = "classical",
        fallback_used: bool = False,
    ) -> None:
        self.repository = repository
        self.model_name = model_name
        self.model_version = model_version
        self.model_backend = model_backend
        self.fallback_used = fallback_used
        self.performance_report_path = performance_report_path

    def statistics(self) -> dict[str, Any]:
        return self.repository.statistics()

    def model_performance(self) -> dict[str, Any]:
        if not self.performance_report_path.is_file():
            raise FileNotFoundError(self.performance_report_path)
        try:
            return json.loads(
                self.performance_report_path.read_text(encoding="utf-8")
            )
        except json.JSONDecodeError as exc:
            raise ValueError("Model performance report is invalid JSON.") from exc
