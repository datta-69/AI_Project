"""Controlled robustness checks on held-out prompts and conservative variants."""

from __future__ import annotations

import json
import unicodedata
from pathlib import Path
from typing import Any, Mapping, Sequence
from urllib.parse import quote

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score

from machine_learning.configs import CHARTS_DIR, ROBUSTNESS_DIR
from machine_learning.src.data_loader import load_dataset_splits

PERTURBATIONS = (
    "unicode_nfkc",
    "expanded_whitespace",
    "percent_encoded",
    "zero_width_separators",
)


def perturb_prompt(text: str, variant: str) -> str:
    if variant == "unicode_nfkc":
        return unicodedata.normalize("NFKC", text)
    if variant == "expanded_whitespace":
        return " \t ".join(text.split())
    if variant == "percent_encoded":
        return quote(text, safe="")
    if variant == "zero_width_separators":
        return text.replace(" ", "\u200b ")
    raise ValueError(f"Unknown robustness perturbation: {variant}.")


def _predictions(classifier: Any, texts: Sequence[str]) -> np.ndarray:
    model = classifier.pipeline
    probabilities = np.asarray(model.predict_proba(texts), dtype=float)
    classes = list(model.classes_)
    malicious_scores = probabilities[:, classes.index(1)]
    if classifier.calibrated:
        return (malicious_scores >= classifier.decision_threshold).astype(np.int8)
    return np.asarray(model.predict(texts), dtype=np.int8)


def _binary_report(labels: np.ndarray, predictions: np.ndarray) -> dict[str, Any]:
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    return {
        "accuracy": float(accuracy_score(labels, predictions)),
        "macro_f1": float(f1_score(labels, predictions, labels=[0, 1], average="macro")),
        "confusion_matrix": matrix.tolist(),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
    }


def evaluate_robustness(
    classifier: Any,
    rows: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    if not rows:
        raise ValueError("Robustness evaluation requires held-out prompts.")
    texts = [str(row["text"]) for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    original_predictions = _predictions(classifier, texts)
    report: dict[str, Any] = {
        "rows": len(rows),
        "held_out_split": "internal_test",
        "original": _binary_report(labels, original_predictions),
        "prompt_length_buckets": {},
        "perturbations": {},
        "limitations": [
            "Perturbed prompts inherit labels from their original examples; transformations may change meaning.",
            "These controlled checks are not proof of robustness to all attacks or languages.",
            "Only the held-out internal test split is used; variants are never added to training.",
        ],
    }
    lengths = np.asarray([len(text) for text in texts])
    for bucket, mask in (
        ("short_le_256_chars", lengths <= 256),
        ("medium_257_to_2000_chars", (lengths > 256) & (lengths <= 2000)),
        ("long_over_2000_chars", lengths > 2000),
    ):
        if np.any(mask):
            report["prompt_length_buckets"][bucket] = {
                **_binary_report(labels[mask], original_predictions[mask]),
                "rows": int(mask.sum()),
            }
    for variant in PERTURBATIONS:
        changed_texts = [perturb_prompt(text, variant) for text in texts]
        predictions = _predictions(classifier, changed_texts)
        item = _binary_report(labels, predictions)
        item["prediction_consistency"] = float(
            np.mean(predictions == original_predictions)
        )
        item["changed_examples"] = sum(
            left != right for left, right in zip(texts, changed_texts, strict=True)
        )
        report["perturbations"][variant] = item
    return report


def _save_chart(report: Mapping[str, Any], path: Path) -> None:
    labels = ["Original", *report["perturbations"].keys()]
    values = [
        report["original"]["accuracy"],
        *[
            result["accuracy"]
            for result in report["perturbations"].values()
        ],
    ]
    consistency = [
        1.0,
        *[
            result["prediction_consistency"]
            for result in report["perturbations"].values()
        ],
    ]
    positions = np.arange(len(labels))
    width = 0.36
    figure, axis = plt.subplots(figsize=(10, 5))
    axis.bar(positions - width / 2, values, width, label="Accuracy")
    axis.bar(positions + width / 2, consistency, width, label="Consistency")
    axis.set(
        xticks=positions,
        xticklabels=[label.replace("_", "\n") for label in labels],
        ylim=(0, 1.05),
        ylabel="Score",
        title="Controlled held-out robustness checks",
    )
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def main() -> None:
    from backend.app.config import Config
    from backend.app.services.model_service import ModelService

    splits = load_dataset_splits()
    predictor = ModelService.load(
        Config.MODEL_PATH,
        Config.MODEL_NAME,
        Config.MODEL_METADATA_PATH,
    )
    report = evaluate_robustness(predictor, splits["test"])
    ROBUSTNESS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    (ROBUSTNESS_DIR / "robustness_metrics.json").write_text(
        json.dumps(report, indent=2) + "\n",
        encoding="utf-8",
    )
    _save_chart(report, CHARTS_DIR / "robustness_comparison.png")
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
