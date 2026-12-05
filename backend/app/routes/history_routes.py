"""Local-only prompt-analysis history endpoints."""

from __future__ import annotations

from flask import Blueprint, abort, current_app, jsonify, request

from backend.app.services.control_plane_service import sanitized_history_item
from backend.app.services.redaction_service import redact_ui_payload

history = Blueprint("history", __name__, url_prefix="/api/history")


@history.get("")
def get_history():
    try:
        limit = int(request.args.get("limit", "20"))
        offset = int(request.args.get("offset", "0"))
    except ValueError:
        abort(400, description="limit and offset must be integers.")
    if not 1 <= limit <= 100 or offset < 0:
        abort(400, description="limit must be 1–100 and offset must be non-negative.")

    classification = request.args.get("classification")
    if classification not in (None, "safe", "malicious"):
        abort(400, description="classification must be 'safe' or 'malicious'.")
    query = request.args.get("q", "").strip()
    if len(query) > 200:
        abort(400, description="Search query is too long.")

    items, total = current_app.extensions["detection_repository"].list(
        limit=limit,
        offset=offset,
        classification=classification,
        query=query or None,
    )
    return jsonify(
        redact_ui_payload(
            {
                "items": [sanitized_history_item(item) for item in items],
                "total": total,
                "limit": limit,
                "offset": offset,
                "prompt_retention_default": False,
            }
        )
    )


@history.delete("/<int:detection_id>")
def delete_history(detection_id: int):
    if not current_app.extensions["detection_repository"].delete(detection_id):
        abort(404, description="Detection history entry not found.")
    return jsonify({"deleted": True, "id": detection_id})
