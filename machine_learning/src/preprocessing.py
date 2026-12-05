"""Shared text normalization used before training and inference."""

from __future__ import annotations


def normalize_prompt(value: object) -> str:
    if not isinstance(value, str):
        raise TypeError("Prompt text must be a string.")
    return value.strip()
