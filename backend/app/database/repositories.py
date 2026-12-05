"""Persistence operations for detection history."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from typing import Any

from sqlalchemy import func, select

from backend.app.database.db import Database
from backend.app.database.models import Detection


class DetectionRepository:
    """Persist prediction metadata; prompt text is opt-in and off by default."""

    def __init__(self, database: Database) -> None:
        self.database = database

    def add(
        self,
        result: dict[str, Any],
        prompt: str,
        store_prompt: bool = False,
    ) -> dict[str, Any]:
        created_at = datetime.now(timezone.utc).isoformat(timespec="seconds")
        with self.database.session() as session:
            detection = Detection(
                created_at=created_at,
                classification=result["classification"],
                confidence=result["confidence"],
                probabilities_json=json.dumps(
                    result["probabilities"],
                    separators=(",", ":"),
                ),
                model_used=result["model_used"],
                model_version=result.get("model_version", "legacy"),
                model_backend=result.get("model_backend", "classical"),
                needs_review=bool(result.get("needs_review", False)),
                prompt_text=prompt if store_prompt else None,
            )
            session.add(detection)
            session.flush()
            detection_id = detection.id
        return {
            "id": detection_id,
            "created_at": created_at,
            "prompt_stored": store_prompt,
        }

    def list(
        self,
        limit: int,
        offset: int,
        classification: str | None = None,
        query: str | None = None,
    ) -> tuple[list[dict[str, Any]], int]:
        conditions = []
        if classification is not None:
            conditions.append(Detection.classification == classification)
        if query:
            conditions.append(Detection.prompt_text.contains(query, autoescape=True))

        with self.database.session() as session:
            total = int(
                session.scalar(
                    select(func.count()).select_from(Detection).where(*conditions)
                )
                or 0
            )
            rows = session.scalars(
                select(Detection)
                .where(*conditions)
                .order_by(Detection.created_at.desc(), Detection.id.desc())
                .limit(limit)
                .offset(offset)
            ).all()
        return [self._serialize(row) for row in rows], total

    def delete(self, detection_id: int) -> bool:
        with self.database.session() as session:
            detection = session.get(Detection, detection_id)
            if detection is None:
                return False
            session.delete(detection)
            return True

    def statistics(self) -> dict[str, Any]:
        with self.database.session() as session:
            rows = session.execute(
                select(Detection.classification, func.count(Detection.id)).group_by(
                    Detection.classification
                )
            ).all()
        counts = {"safe": 0, "malicious": 0}
        for classification, count in rows:
            counts[classification] = int(count)
        return {
            "total_prompts_analyzed": sum(counts.values()),
            "classification_counts": counts,
        }

    @staticmethod
    def _serialize(row: Detection) -> dict[str, Any]:
        return {
            "id": row.id,
            "created_at": row.created_at,
            "classification": row.classification,
            "confidence": row.confidence,
            "probabilities": json.loads(row.probabilities_json),
            "model_used": row.model_used,
            "model_version": row.model_version,
            "model_backend": row.model_backend,
            "needs_review": row.needs_review,
            "prompt_stored": row.prompt_text is not None,
            "prompt_text": row.prompt_text,
        }
