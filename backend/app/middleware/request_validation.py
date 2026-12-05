"""Shared JSON request parsing."""

from __future__ import annotations

from typing import Any

from flask import request
from werkzeug.exceptions import BadRequest, UnsupportedMediaType


def get_json_object() -> dict[str, Any]:
    if not request.is_json:
        raise UnsupportedMediaType(description="Send application/json.")
    payload = request.get_json()
    if not isinstance(payload, dict):
        raise BadRequest(description="JSON body must be an object.")
    return payload
