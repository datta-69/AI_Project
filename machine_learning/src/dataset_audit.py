"""Load and audit the public prompt-injection dataset without training a model."""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

from machine_learning.configs import REPORTS_DIR
from machine_learning.configs.dataset_config import DATASET_CONFIG, DATASET_ID
from machine_learning.src.data_loader import load_dataset_splits

REQUIRED_FIELDS = {"text", "label", "category", "group_id"}


def audit_splits(
    splits: Mapping[str, Iterable[Mapping[str, Any]]],
) -> dict[str, Any]:
    """Summarize data quality and check group separation across supplied splits."""
    split_names = set(splits)
    if not {"train", "validation", "test"}.issubset(split_names):
        raise ValueError("Dataset must provide train, validation, and test splits.")

    report: dict[str, Any] = {
        "split_rows": {},
        "label_counts": {},
        "category_counts": {},
        "category_label_counts": {},
        "missing_or_blank": {},
        "duplicate_text_rows": {},
        "group_overlap": {},
        "exact_text_overlap": {},
    }
    group_sets: dict[str, set[str]] = {}
    text_sets: dict[str, set[str]] = {}

    for split_name, rows_iter in splits.items():
        rows = list(rows_iter)
        if not rows:
            raise ValueError(f"Dataset split {split_name!r} is empty.")
        missing_fields = REQUIRED_FIELDS.difference(rows[0])
        if missing_fields:
            raise ValueError(
                f"Split {split_name!r} is missing required fields: "
                f"{', '.join(sorted(missing_fields))}."
            )

        labels: Counter[str] = Counter()
        categories: Counter[str] = Counter()
        category_labels: dict[str, Counter[str]] = {}
        missing: Counter[str] = Counter()
        texts: Counter[str] = Counter()
        groups: set[str] = set()

        for row in rows:
            for field in REQUIRED_FIELDS:
                value = row.get(field)
                if value is None or (isinstance(value, str) and not value.strip()):
                    missing[field] += 1

            label = row.get("label")
            category = row.get("category")
            text = row.get("text")
            group_id = row.get("group_id")
            label_key = str(label)
            category_key = str(category)
            labels[label_key] += 1
            categories[category_key] += 1
            category_labels.setdefault(category_key, Counter())[label_key] += 1

            if isinstance(text, str) and text.strip():
                texts[text.strip()] += 1
            if isinstance(group_id, str) and group_id.strip():
                groups.add(group_id.strip())

        report["split_rows"][split_name] = len(rows)
        report["label_counts"][split_name] = dict(sorted(labels.items()))
        report["category_counts"][split_name] = dict(sorted(categories.items()))
        report["category_label_counts"][split_name] = {
            category: dict(sorted(counts.items()))
            for category, counts in sorted(category_labels.items())
        }
        report["missing_or_blank"][split_name] = dict(sorted(missing.items()))
        report["duplicate_text_rows"][split_name] = sum(
            count - 1 for count in texts.values() if count > 1
        )
        group_sets[split_name] = groups
        text_sets[split_name] = set(texts)

    for left, right in (
        ("train", "validation"),
        ("train", "test"),
        ("validation", "test"),
    ):
        pair = f"{left}_vs_{right}"
        report["group_overlap"][pair] = len(group_sets[left] & group_sets[right])
        report["exact_text_overlap"][pair] = len(text_sets[left] & text_sets[right])

    report["total_rows"] = sum(report["split_rows"].values())
    report["native_labeling"] = "binary: 0=benign, 1=malicious"
    report["three_class_labels_available"] = False
    return report


def load_and_audit() -> dict[str, Any]:
    """Download the configured dataset via Hugging Face Datasets and audit it."""
    return audit_splits(load_dataset_splits())


def main() -> None:
    report = load_and_audit()
    output_path = REPORTS_DIR / "dataset_audit.json"
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2))
    print(f"\nAudit saved to {output_path}")


if __name__ == "__main__":
    main()
