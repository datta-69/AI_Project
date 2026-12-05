"""Prompt-analysis REST endpoint."""

from __future__ import annotations

from flask import Blueprint, current_app, jsonify

from backend.app.middleware.request_validation import get_json_object
from backend.app.schemas.detection_schema import validate_analysis_payload

detection = Blueprint("detection", __name__, url_prefix="/api")


@detection.post("/analyze")
def analyze():
    payload = get_json_object()
    prompt, store_prompt = validate_analysis_payload(
        payload,
        current_app.config["MAX_PROMPT_CHARS"],
    )
    result = current_app.extensions["detection_service"].analyze(
        prompt,
        store_prompt,
    )
    return jsonify(result), 201
