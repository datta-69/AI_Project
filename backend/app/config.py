"""Environment-backed configuration for the Flask application."""

from __future__ import annotations

import os
import shlex
from pathlib import Path
from typing import Any

from machine_learning.configs.model_config import (
    HIGH_RISK_THRESHOLD as DEFAULT_HIGH_RISK_THRESHOLD,
    LOW_RISK_THRESHOLD as DEFAULT_LOW_RISK_THRESHOLD,
    STAGE2_TIMEOUT_MS as DEFAULT_STAGE2_TIMEOUT_MS,
)

PROJECT_ROOT = Path(__file__).resolve().parents[2]


def _parse_dotenv_line(line: str) -> tuple[str, str] | None:
    stripped = line.strip()
    if not stripped or stripped.startswith("#"):
        return None
    if stripped.startswith("export "):
        stripped = stripped[7:].strip()
    if "=" not in stripped:
        return None
    key, raw_value = stripped.split("=", 1)
    key = key.strip()
    if not key:
        return None
    value = raw_value.strip()
    if not value:
        return key, ""
    if value[0] in {"'", '"'}:
        quote = value[0]
        if len(value) >= 2 and value[-1] == quote:
            inner = value[1:-1]
            if quote == '"':
                inner = (
                    inner.replace(r"\n", "\n")
                    .replace(r"\t", "\t")
                    .replace(r"\"", '"')
                    .replace(r"\\", "\\")
                )
            return key, inner
    try:
        tokens = shlex.split(value, comments=True, posix=True)
        return key, " ".join(tokens)
    except ValueError:
        return key, value.split("#", 1)[0].strip()


def load_dotenv_file(env_path: Path | None = None) -> Path | None:
    """Load a local .env file without overriding existing process variables."""
    explicit_env = os.environ.get("PROMPTSHIELD_ENV_FILE")
    if env_path is None:
        if os.environ.get("PYTEST_CURRENT_TEST") and not explicit_env:
            return None
        env_path = Path(explicit_env) if explicit_env else PROJECT_ROOT / ".env"
    if not env_path.is_file():
        return None
    try:
        from dotenv import load_dotenv  # type: ignore[import-not-found]
    except ImportError:
        for line in env_path.read_text(encoding="utf-8").splitlines():
            parsed = _parse_dotenv_line(line)
            if parsed is not None:
                key, value = parsed
                os.environ.setdefault(key, value)
        return env_path
    load_dotenv(env_path, override=False)
    return env_path


load_dotenv_file()


def _optional_path(value: str | None) -> Path | None:
    if value is None:
        return None
    stripped = value.strip()
    return Path(stripped) if stripped else None


def _bool_env(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().casefold() in {"true", "1", "yes"}


class Config:
    SECRET_KEY = os.environ.get("SECRET_KEY")
    DATABASE_URL = os.environ.get("DATABASE_URL")
    MODEL_PATH = Path(
        os.environ.get(
            "MODEL_PATH",
            PROJECT_ROOT / "machine_learning/saved_models/best_model.joblib",
        )
    )
    MODEL_METADATA_PATH = Path(
        os.environ.get(
            "MODEL_METADATA_PATH",
            PROJECT_ROOT / "machine_learning/model_registry/production_model.json",
        )
    )
    MODEL_BACKEND = os.environ.get("MODEL_BACKEND", "classical").casefold()
    TRANSFORMER_MODEL_PATH = _optional_path(os.environ.get("TRANSFORMER_MODEL_PATH"))
    DATABASE_PATH = Path(
        os.environ.get(
            "DATABASE_PATH",
            PROJECT_ROOT / "backend/instance/detections.sqlite3",
        )
    )
    PERFORMANCE_REPORT_PATH = Path(
        os.environ.get(
            "PERFORMANCE_REPORT_PATH",
            PROJECT_ROOT
            / "machine_learning/evaluation_results/metrics/model_performance.json",
        )
    )
    PERFORMANCE_FIGURES_DIR = Path(
        os.environ.get(
            "PERFORMANCE_FIGURES_DIR",
            PROJECT_ROOT / "machine_learning/evaluation_results/charts",
        )
    )
    PERFORMANCE_CONFUSION_MATRICES_DIR = Path(
        os.environ.get(
            "PERFORMANCE_CONFUSION_MATRICES_DIR",
            PROJECT_ROOT / "machine_learning/evaluation_results/confusion_matrices",
        )
    )
    TEMPLATE_DIR = PROJECT_ROOT / "frontend/pages"
    STATIC_DIR = PROJECT_ROOT / "frontend/public"
    FRONTEND_SRC_DIR = PROJECT_ROOT / "frontend/src"
    MAX_PROMPT_CHARS = int(os.environ.get("MAX_PROMPT_CHARS", "10000"))
    CASCADE_TRANSFORMER_MODEL_PATH = _optional_path(
        os.environ.get("PROMPTSHIELD_CASCADE_TRANSFORMER_MODEL_PATH")
    )
    REDIS_URL = os.environ.get("PROMPTSHIELD_REDIS_URL") or None
    ADMIN_API_KEY = os.environ.get("PROMPTSHIELD_ADMIN_API_KEY") or None
    POLICY_VERSION = os.environ.get(
        "PROMPTSHIELD_POLICY_VERSION",
        "promptshield-policy-v1",
    )
    LOW_RISK_THRESHOLD = float(
        os.environ.get(
            "PROMPTSHIELD_LOW_RISK_THRESHOLD",
            str(DEFAULT_LOW_RISK_THRESHOLD),
        )
    )
    HIGH_RISK_THRESHOLD = float(
        os.environ.get(
            "PROMPTSHIELD_HIGH_RISK_THRESHOLD",
            str(DEFAULT_HIGH_RISK_THRESHOLD),
        )
    )
    STAGE2_TIMEOUT_MS = float(
        os.environ.get(
            "PROMPTSHIELD_STAGE2_TIMEOUT_MS",
            str(DEFAULT_STAGE2_TIMEOUT_MS),
        )
    )
    MAX_CONTENT_LENGTH = max(64 * 1024, MAX_PROMPT_CHARS * 4 + 8192)
    MODEL_NAME = os.environ.get("MODEL_NAME", "PromptShield Classical")

    @classmethod
    def from_environment(cls) -> dict[str, Any]:
        """Snapshot current process environment values for app initialization."""
        max_prompt_chars = int(os.environ.get("MAX_PROMPT_CHARS", "10000"))
        return {
            "SECRET_KEY": os.environ.get("SECRET_KEY"),
            "DATABASE_URL": os.environ.get("DATABASE_URL"),
            "MODEL_PATH": Path(
                os.environ.get(
                    "MODEL_PATH",
                    PROJECT_ROOT / "machine_learning/saved_models/best_model.joblib",
                )
            ),
            "MODEL_METADATA_PATH": Path(
                os.environ.get(
                    "MODEL_METADATA_PATH",
                    PROJECT_ROOT
                    / "machine_learning/model_registry/production_model.json",
                )
            ),
            "MODEL_BACKEND": os.environ.get("MODEL_BACKEND", "classical").casefold(),
            "TRANSFORMER_MODEL_PATH": _optional_path(
                os.environ.get("TRANSFORMER_MODEL_PATH")
            ),
            "DATABASE_PATH": Path(
                os.environ.get(
                    "DATABASE_PATH",
                    PROJECT_ROOT / "backend/instance/detections.sqlite3",
                )
            ),
            "PERFORMANCE_REPORT_PATH": Path(
                os.environ.get(
                    "PERFORMANCE_REPORT_PATH",
                    PROJECT_ROOT
                    / "machine_learning/evaluation_results/metrics/model_performance.json",
                )
            ),
            "MAX_PROMPT_CHARS": max_prompt_chars,
            "CASCADE_TRANSFORMER_MODEL_PATH": _optional_path(
                os.environ.get("PROMPTSHIELD_CASCADE_TRANSFORMER_MODEL_PATH")
            ),
            "REDIS_URL": os.environ.get("PROMPTSHIELD_REDIS_URL") or None,
            "ADMIN_API_KEY": os.environ.get("PROMPTSHIELD_ADMIN_API_KEY") or None,
            "POLICY_VERSION": os.environ.get(
                "PROMPTSHIELD_POLICY_VERSION",
                "promptshield-policy-v1",
            ),
            "LOW_RISK_THRESHOLD": float(
                os.environ.get(
                    "PROMPTSHIELD_LOW_RISK_THRESHOLD",
                    str(DEFAULT_LOW_RISK_THRESHOLD),
                )
            ),
            "HIGH_RISK_THRESHOLD": float(
                os.environ.get(
                    "PROMPTSHIELD_HIGH_RISK_THRESHOLD",
                    str(DEFAULT_HIGH_RISK_THRESHOLD),
                )
            ),
            "STAGE2_TIMEOUT_MS": float(
                os.environ.get(
                    "PROMPTSHIELD_STAGE2_TIMEOUT_MS",
                    str(DEFAULT_STAGE2_TIMEOUT_MS),
                )
            ),
            "MAX_CONTENT_LENGTH": max(64 * 1024, max_prompt_chars * 4 + 8192),
            "MODEL_NAME": os.environ.get("MODEL_NAME", "PromptShield Classical"),
        }
