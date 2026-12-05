"""Health, dashboard, and model-performance API endpoints."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify

from backend.app.services.redaction_service import redact_ui_payload

analytics = Blueprint("analytics", __name__, url_prefix="/api")


@analytics.get("/health")
def health():
    predictor = current_app.extensions["prompt_predictor"]
    return jsonify(
        redact_ui_payload(
            {
                "status": "Healthy",
                "model_version": str(getattr(predictor, "model_version", "unknown")),
                "policy_version": str(current_app.config["POLICY_VERSION"]),
            }
        )
    )


@analytics.get("/statistics")
def statistics():
    result = current_app.extensions["analytics_service"].statistics()
    return jsonify(redact_ui_payload(result))


@analytics.get("/model-performance")
def model_performance():
    try:
        report = current_app.extensions["analytics_service"].model_performance()
    except FileNotFoundError:
        return jsonify(
            {
                "error": "Not Found",
                "message": "Model performance report is not available.",
            }
        ), 404
    except ValueError:
        return jsonify(
            {
                "error": "Service Unavailable",
                "message": "Model performance report is invalid JSON.",
            }
        ), 503
    return jsonify(
        redact_ui_payload(
            {
                "status": "Available",
                "model_version": str(
                    getattr(current_app.extensions["prompt_predictor"], "model_version", "unknown")
                ),
                "policy_version": str(current_app.config["POLICY_VERSION"]),
            }
        )
    )
