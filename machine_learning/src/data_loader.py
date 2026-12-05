"""Load the configured public dataset and expose its official splits."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

from machine_learning.configs import COMBINED_DATA_DIR, PROCESSED_DATASET_PATH
from machine_learning.configs.dataset_config import (
    DATASET_CONFIG,
    DATASET_ID,
    SPLIT_NAMES,
)


def load_dataset_splits() -> dict[str, Any]:
    combined_files = {
        "train": COMBINED_DATA_DIR / "training_dataset.csv",
        "validation": COMBINED_DATA_DIR / "validation_dataset.csv",
        "test": COMBINED_DATA_DIR / "internal_test_dataset.csv",
    }
    if all(path.is_file() for path in combined_files.values()):
        return {
            split: _load_combined_csv(path)
            for split, path in combined_files.items()
        }
    if PROCESSED_DATASET_PATH.is_file():
        return _load_processed_csv(PROCESSED_DATASET_PATH)

    try:
        from datasets import load_dataset
    except ImportError as exc:
        raise RuntimeError(
            "The 'datasets' package is required. Install project dependencies "
            "with: python -m pip install -r requirements.txt"
        ) from exc

    dataset = load_dataset(DATASET_ID, DATASET_CONFIG)
    return {split: dataset[split] for split in SPLIT_NAMES}


def load_external_test_rows() -> list[dict[str, Any]]:
    """Load the license-attributed, deduplicated external evaluation CSV."""
    path = COMBINED_DATA_DIR / "external_test_dataset.csv"
    if not path.is_file():
        raise FileNotFoundError(
            f"External evaluation dataset not found at {path}. "
            "Run python -m scripts.prepare_datasets."
        )
    return _load_combined_csv(path)


def _load_combined_csv(path: Path) -> list[dict[str, Any]]:
    frame = pd.read_csv(path)
    required = {"text", "label", "duplicate_group_id", "dataset_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Combined dataset is missing columns: {', '.join(sorted(missing))}."
        )
    if frame.empty:
        raise ValueError(f"Combined dataset at {path} contains no rows.")
    if frame["text"].isna().any() or frame["label"].isna().any():
        raise ValueError(f"Combined dataset at {path} has missing required values.")
    frame["label"] = frame["label"].astype("int64")
    frame["group_id"] = frame["duplicate_group_id"].astype(str)
    return frame.to_dict(orient="records")


def _load_processed_csv(path: Path) -> dict[str, list[dict[str, Any]]]:
    frame = pd.read_csv(path)
    required = {"text", "label", "split", "category", "group_id"}
    missing = required.difference(frame.columns)
    if missing:
        raise ValueError(
            f"Processed dataset is missing columns: {', '.join(sorted(missing))}."
        )
    if frame.empty:
        raise ValueError("Processed dataset contains no records.")
    if frame["split"].isna().any():
        raise ValueError("Processed dataset contains records without a split.")

    splits = {
        split_name: frame.loc[frame["split"] == split_name]
        .drop(columns=["split"])
        .to_dict(orient="records")
        for split_name in SPLIT_NAMES
    }
    if any(not rows for rows in splits.values()):
        raise ValueError("Processed dataset must contain train, validation, and test.")
    return splits
