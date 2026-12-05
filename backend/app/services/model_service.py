"""Loading of the serialized production model."""

from __future__ import annotations

import hashlib
import hmac
import json
import logging
import os
from pathlib import Path
import re
from typing import Any

import joblib

from machine_learning.src.predict import PromptClassifier
from machine_learning.src.transformer_predict import TransformerTextModel

LOGGER = logging.getLogger(__name__)
ALLOW_UNVERIFIED_MODEL_ENV = "PROMPTSHIELD_ALLOW_UNVERIFIED_MODEL"


def _allow_unverified_classical_artifact() -> bool:
    return os.environ.get(ALLOW_UNVERIFIED_MODEL_ENV, "").strip().casefold() in {
        "true",
        "1",
        "yes",
    }


class ModelService:
    @staticmethod
    def load_transformer(model_dir: Path) -> PromptClassifier:
        """Load a verified local transformer artifact without remote downloads."""
        return ModelService._load_transformer(model_dir)

    @staticmethod
    def load(
        model_path: Path,
        model_name: str,
        metadata_path: Path | None = None,
        *,
        backend: str = "classical",
        transformer_model_path: Path | None = None,
    ) -> PromptClassifier:
        if backend not in {"classical", "transformer"}:
            raise ValueError(f"Unsupported model backend: {backend}.")
        if backend == "transformer":
            if transformer_model_path is None:
                raise ValueError("A local transformer model path is required.")
            try:
                return ModelService._load_transformer(transformer_model_path)
            except (FileNotFoundError, ImportError, OSError) as exc:
                LOGGER.warning(
                    "Local transformer unavailable (%s); using the configured "
                    "classical model.",
                    type(exc).__name__,
                )
                return ModelService._load_classical(
                    model_path,
                    model_name,
                    metadata_path,
                    fallback_reason="transformer_unavailable",
                )
        return ModelService._load_classical(model_path, model_name, metadata_path)

    @staticmethod
    def _load_classical(
        model_path: Path,
        model_name: str,
        metadata_path: Path | None,
        *,
        fallback_reason: str | None = None,
    ) -> PromptClassifier:
        if not model_path.is_file():
            raise FileNotFoundError(
                f"Trained model not found at {model_path}. "
                "Run 'python -m machine_learning.src.train_classical' first."
            )
        metadata: dict[str, Any] = {}
        if metadata_path is not None and metadata_path.is_file():
            try:
                loaded_metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
            except (OSError, json.JSONDecodeError) as exc:
                raise ValueError(f"Unable to read model metadata at {metadata_path}.") from exc
            if not isinstance(loaded_metadata, dict):
                raise ValueError(f"Model metadata at {metadata_path} must be a JSON object.")
            metadata = loaded_metadata
        allow_unverified = _allow_unverified_classical_artifact()
        expected_digest = metadata.get("artifact_sha256")
        if not allow_unverified:
            if not isinstance(expected_digest, str) or not re.fullmatch(
                r"[0-9a-fA-F]{64}",
                expected_digest,
            ):
                raise ValueError(
                    "Model metadata must include a valid artifact_sha256 before loading."
                )
            actual_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if not hmac.compare_digest(actual_digest, expected_digest.casefold()):
                raise ValueError(
                    f"Model artifact checksum does not match metadata at {metadata_path}."
                )
        elif not isinstance(expected_digest, str) or not re.fullmatch(
            r"[0-9a-fA-F]{64}",
            expected_digest,
        ):
            LOGGER.warning(
                "%s is enabled; loading a classical model without a valid artifact hash.",
                ALLOW_UNVERIFIED_MODEL_ENV,
            )
        else:
            actual_digest = hashlib.sha256(model_path.read_bytes()).hexdigest()
            if not hmac.compare_digest(actual_digest, expected_digest.casefold()):
                LOGGER.warning(
                    "%s is enabled; loading a classical model despite an artifact hash mismatch.",
                    ALLOW_UNVERIFIED_MODEL_ENV,
                )

        model = joblib.load(model_path)
        hyperparameters = metadata.get("hyperparameters", {})
        if not isinstance(hyperparameters, dict):
            raise ValueError("Model metadata hyperparameters must be an object.")
        return PromptClassifier(
            model,
            (
                f"{metadata.get('model_name') or model_name} (classical fallback)"
                if fallback_reason
                else str(metadata.get("model_name") or model_name)
            ),
            model_version=str(metadata.get("model_version") or "legacy"),
            decision_threshold=float(
                hyperparameters.get("decision_threshold", 0.5)
            ),
            calibrated=hyperparameters.get("calibration") == "sigmoid",
            fallback_used=fallback_reason is not None,
            fallback_reason=fallback_reason,
        )

    @staticmethod
    def _load_transformer(model_dir: Path) -> PromptClassifier:
        metadata_path = model_dir / "promptshield_metadata.json"
        try:
            metadata = json.loads(metadata_path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            raise FileNotFoundError(
                f"Transformer registry metadata not found at {metadata_path}."
            ) from None
        except (OSError, json.JSONDecodeError) as exc:
            raise ValueError(f"Unable to read transformer metadata at {metadata_path}.") from exc
        if not isinstance(metadata, dict):
            raise ValueError("Transformer metadata must be a JSON object.")

        model_root = model_dir.resolve()
        artifacts = metadata.get("artifact_files")
        if not isinstance(artifacts, list) or not artifacts:
            raise ValueError("Transformer metadata is missing its artifact checksums.")
        for item in artifacts:
            if not isinstance(item, dict):
                raise ValueError("Transformer artifact manifest contains an invalid entry.")
            relative_path = Path(str(item.get("path", "")))
            artifact_path = (model_root / relative_path).resolve()
            if model_root not in artifact_path.parents or not artifact_path.is_file():
                raise ValueError("Transformer artifact path is invalid or missing.")
            actual_digest = hashlib.sha256(artifact_path.read_bytes()).hexdigest()
            if actual_digest != item.get("sha256"):
                raise ValueError(f"Transformer artifact checksum mismatch: {relative_path}.")

        hyperparameters = metadata.get("hyperparameters", {})
        if not isinstance(hyperparameters, dict):
            raise ValueError("Transformer hyperparameters must be an object.")
        model = TransformerTextModel.load_local(
            model_dir,
            max_length=int(hyperparameters.get("max_length", 256)),
        )
        return PromptClassifier(
            model,
            str(metadata.get("model_name") or "PromptShield Transformer"),
            model_version=str(metadata.get("model_version") or "unknown"),
            decision_threshold=float(
                metadata.get(
                    "decision_threshold",
                    hyperparameters.get("decision_threshold", 0.5),
                )
            ),
            calibrated=False,
            apply_decision_threshold=True,
            model_backend="transformer",
        )
