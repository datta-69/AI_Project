"""Validation for prompt-analysis request payloads."""

from __future__ import annotations

from typing import Any

from werkzeug.exceptions import BadRequest, RequestEntityTooLarge


def validate_analysis_payload(
    payload: dict[str, Any],
    max_prompt_chars: int,
) -> tuple[str, bool]:
    prompt = payload.get("prompt")
    if not isinstance(prompt, str):
        raise BadRequest(description="'prompt' must be a string.")
    prompt = prompt.strip()
    if not prompt:
        raise BadRequest(description="'prompt' cannot be empty.")
    if len(prompt) > max_prompt_chars:
        raise RequestEntityTooLarge(
            description=f"Prompt exceeds the {max_prompt_chars} character limit."
        )

    store_prompt = payload.get("store_prompt", False)
    if not isinstance(store_prompt, bool):
        raise BadRequest(description="'store_prompt' must be a boolean.")
    return prompt, store_prompt
