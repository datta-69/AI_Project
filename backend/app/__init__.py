"""Flask application factory and extension wiring."""

from __future__ import annotations

import hmac
import logging
from ipaddress import ip_address
from pathlib import Path
import re
from typing import Any, Mapping
from uuid import uuid4

from flask import Flask, g, jsonify, request

from backend.app.config import Config
from backend.app.database.db import Database
from backend.app.database.repositories import DetectionRepository
from backend.app.middleware.error_handler import register_error_handlers
from backend.app.routes import register_blueprints
from backend.app.services.analytics_service import AnalyticsService
from backend.app.services.detection_service import DetectionService
from backend.app.services.model_service import ModelService
from backend.app.services.rate_limiter import build_rate_limiter
from machine_learning.src.cascade_detector import CascadeDetector
from machine_learning.src.hybrid_detector import HybridDetector
from machine_learning.src.predict import PromptClassifier

LOCAL_ONLY_ENDPOINTS = frozenset(
    {
        "history.get_history",
        "history.delete_history",
        "analytics.statistics",
    }
)
LOCAL_API_ADMIN_ENDPOINTS = frozenset(
    {
        "detection.analyze",
    }
)
LOCAL_HOST_HEADER = re.compile(
    r"(?:localhost|127\.0\.0\.1|\[::1\])(?::([0-9]{1,5}))?\Z",
    re.IGNORECASE,
)
LOGGER = logging.getLogger(__name__)


def _uses_trusted_local_host(host: str | None) -> bool:
    if host is None:
        return False
    match = LOCAL_HOST_HEADER.fullmatch(host)
    if match is None:
        return False
    port = match.group(1)
    return port is None or 1 <= int(port) <= 65535


def create_app(
    config_overrides: Mapping[str, Any] | None = None,
    predictor: PromptClassifier | None = None,
) -> Flask:
    app = Flask(
        __name__,
        template_folder=str(Config.TEMPLATE_DIR),
        static_folder=str(Config.STATIC_DIR),
        static_url_path="/static",
    )
    app.config.from_object(Config)
    app.config.update(Config.from_environment())
    if config_overrides:
        app.config.update(config_overrides)
    if app.config["MAX_PROMPT_CHARS"] < 1:
        raise ValueError("MAX_PROMPT_CHARS must be a positive integer.")
    if not config_overrides or "MAX_CONTENT_LENGTH" not in config_overrides:
        app.config["MAX_CONTENT_LENGTH"] = max(
            64 * 1024,
            int(app.config["MAX_PROMPT_CHARS"]) * 4 + 8192,
        )

    if predictor is None:
        raw_transformer_path = app.config.get("TRANSFORMER_MODEL_PATH")
        predictor = ModelService.load(
            Path(app.config["MODEL_PATH"]),
            app.config["MODEL_NAME"],
            Path(app.config["MODEL_METADATA_PATH"]),
            backend=app.config["MODEL_BACKEND"],
            transformer_model_path=(
                Path(raw_transformer_path) if raw_transformer_path else None
            ),
        )
    if not isinstance(predictor, HybridDetector):
        predictor = HybridDetector(
            predictor,
            max_prompt_chars=app.config["MAX_PROMPT_CHARS"],
        )

    database = Database(
        app.config["DATABASE_URL"] or app.config["DATABASE_PATH"]
    )
    repository = DetectionRepository(database)
    secondary_predictor = None
    transformer_path = app.config.get("CASCADE_TRANSFORMER_MODEL_PATH")
    if transformer_path:
        try:
            secondary_predictor = ModelService.load_transformer(Path(transformer_path))
        except (FileNotFoundError, ImportError, OSError) as exc:
            LOGGER.warning(
                "Optional cascade transformer unavailable (%s); continuing with primary detector.",
                type(exc).__name__,
            )
    cascade_detector = CascadeDetector(
        predictor,
        secondary_predictor,
        low_risk_threshold=float(app.config["LOW_RISK_THRESHOLD"]),
        high_risk_threshold=float(app.config["HIGH_RISK_THRESHOLD"]),
        stage2_timeout_ms=float(app.config["STAGE2_TIMEOUT_MS"]),
    )
    analyze_rate_limiter = build_rate_limiter(app.config.get("REDIS_URL"))
    detection_service = DetectionService(
        cascade_detector,
        repository,
    )
    analytics_service = AnalyticsService(
        repository,
        cascade_detector.model_name,
        Path(app.config["PERFORMANCE_REPORT_PATH"]),
        model_version=cascade_detector.model_version,
        model_backend=cascade_detector.model_backend,
        fallback_used=cascade_detector.fallback_used,
    )
    app.extensions["prompt_predictor"] = cascade_detector
    app.extensions["detection_service"] = detection_service
    app.extensions["detection_repository"] = repository
    app.extensions["analytics_service"] = analytics_service
    app.extensions["analyze_rate_limiter"] = analyze_rate_limiter

    register_blueprints(app)
    register_error_handlers(app)

    def _is_trusted_loopback_request() -> bool:
        try:
            is_local_client = bool(
                request.remote_addr and ip_address(request.remote_addr).is_loopback
            )
        except ValueError:
            is_local_client = False
        return is_local_client and _uses_trusted_local_host(request.host)

    def _extracted_admin_token() -> str | None:
        authorization = request.headers.get("Authorization")
        if isinstance(authorization, str) and authorization.startswith("Bearer "):
            token = authorization[7:].strip()
            return token or None
        api_key = request.headers.get("X-API-Key")
        if isinstance(api_key, str) and api_key.strip():
            return api_key.strip()
        return None

    @app.before_request
    def assign_request_correlation_id():
        g.request_id = uuid4().hex

    @app.before_request
    def restrict_local_api_access():
        if request.endpoint in LOCAL_API_ADMIN_ENDPOINTS:
            if not _is_trusted_loopback_request():
                return jsonify(
                    {
                        "error": "Forbidden",
                        "message": "This API is available only to local clients.",
                    }
                ), 403
            admin_key = app.config.get("ADMIN_API_KEY")
            if admin_key:
                supplied = _extracted_admin_token()
                if not supplied or not hmac.compare_digest(supplied, str(admin_key)):
                    return jsonify(
                        {
                            "error": "Unauthorized",
                            "message": "Valid PromptShield admin authentication is required.",
                        }
                    ), 401
            if request.endpoint == "detection.analyze":
                limiter = app.extensions["analyze_rate_limiter"]
                if not limiter.allow("api-analyze", 60):
                    return jsonify(
                        {
                            "error": "Too Many Requests",
                            "message": "Analysis request limit exceeded.",
                        }
                    ), 429
            return None
        if request.endpoint not in LOCAL_ONLY_ENDPOINTS:
            return None
        if not _is_trusted_loopback_request():
            return jsonify(
                {
                    "error": "Forbidden",
                    "message": (
                        "History and dashboard activity are available only "
                        "to local clients using a trusted localhost host."
                    ),
                }
            ), 403
        return None

    @app.after_request
    def add_security_headers(response):
        request_id = getattr(g, "request_id", None)
        if request_id:
            response.headers.setdefault("X-Request-ID", request_id)
        response.headers.setdefault("X-Content-Type-Options", "nosniff")
        response.headers.setdefault("X-Frame-Options", "DENY")
        response.headers.setdefault("Referrer-Policy", "no-referrer")
        response.headers.setdefault(
            "Content-Security-Policy",
            "default-src 'self'; "
            "script-src 'self'; "
            "style-src 'self' 'unsafe-inline'; "
            "img-src 'self' data:; "
            "connect-src 'self'; "
            "font-src 'self' data:; "
            "object-src 'none'; base-uri 'self'; frame-ancestors 'none'",
        )
        if request.path.startswith("/api/"):
            response.headers["Cache-Control"] = "no-store"
        return response

    return app
