"""Fine-tune a locally saved transformer classifier without training at app startup."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
    roc_auc_score,
)

from machine_learning.configs import CHARTS_DIR, METRICS_DIR, SAVED_MODELS_DIR
from machine_learning.configs.model_config import MAX_VALIDATION_FALSE_POSITIVE_RATE
from machine_learning.src.data_loader import load_dataset_splits, load_external_test_rows

CHECKPOINTS = {
    "distilbert-base-uncased": {
        "revision": "12040accade4e8a0f71eabdb258fecc2e7e948be",
        "license": "Apache-2.0",
        "safetensors_available": True,
    },
    "microsoft/deberta-v3-base": {
        "revision": "8ccc9b6f36199bec6961081d44eb72fb3f7353f3",
        "license": "MIT",
        "safetensors_available": False,
    },
}
RANDOM_STATE = 42


def _metrics(
    labels: Sequence[int],
    logits: np.ndarray,
    decision_threshold: float = 0.5,
) -> dict[str, Any]:
    probabilities = _softmax(logits)[:, 1]
    predictions = (probabilities >= decision_threshold).astype(np.int8)
    precision, recall, f1, support = precision_recall_fscore_support(
        labels,
        predictions,
        labels=[0, 1],
        zero_division=0,
    )
    matrix = confusion_matrix(labels, predictions, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    two_classes = len(set(int(value) for value in labels)) == 2
    return {
        "decision_threshold": decision_threshold,
        "accuracy": float(accuracy_score(labels, predictions)),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "macro_f1": float(f1_score(labels, predictions, average="macro")),
        "weighted_f1": float(f1_score(labels, predictions, average="weighted")),
        "roc_auc": float(roc_auc_score(labels, probabilities)) if two_classes else None,
        "pr_auc": float(average_precision_score(labels, probabilities)) if two_classes else None,
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            labels,
            predictions,
            labels=[0, 1],
            target_names=["safe", "malicious"],
            zero_division=0,
            output_dict=True,
        ),
        "per_class": {
            "safe": {
                "precision": float(precision[0]),
                "recall": float(recall[0]),
                "f1": float(f1[0]),
                "support": int(support[0]),
            },
            "malicious": {
                "precision": float(precision[1]),
                "recall": float(recall[1]),
                "f1": float(f1[1]),
                "support": int(support[1]),
            },
        },
    }


def _threshold_for_macro_f1(
    labels: Sequence[int],
    logits: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    if set(int(label) for label in labels) != {0, 1}:
        raise ValueError("Validation data must contain both classes.")
    labels_array = np.asarray(labels, dtype=np.int8)
    probabilities = _softmax(logits)[:, 1]
    thresholds = list(np.linspace(0.1, 0.9, 81)) + [1.0]
    benign_scores = np.sort(probabilities[labels_array == 0])
    max_false_positives = int(
        np.floor(MAX_VALIDATION_FALSE_POSITIVE_RATE * len(benign_scores))
    )
    if len(benign_scores) and max_false_positives < len(benign_scores):
        safe_threshold = float(
            np.nextafter(benign_scores[-(max_false_positives + 1)], np.inf)
        )
        if safe_threshold <= 1.0:
            thresholds.append(safe_threshold)

    candidates: list[tuple[float, dict[str, Any], tuple[float, float, float]]] = []
    for threshold in sorted(set(thresholds)):
        metrics = _metrics(labels, logits, float(threshold))
        ranking = (
            metrics["macro_f1"],
            metrics["per_class"]["malicious"]["recall"],
            -float(metrics["false_positive_rate"] or 0.0),
        )
        candidates.append((float(threshold), metrics, ranking))
    eligible = [
        candidate
        for candidate in candidates
        if candidate[1]["false_positive_rate"] is not None
        and candidate[1]["false_positive_rate"] <= MAX_VALIDATION_FALSE_POSITIVE_RATE
    ]
    target_met = bool(eligible)
    best_threshold, best_metrics, _ = max(
        eligible or candidates,
        key=lambda candidate: candidate[2],
    )
    best_metrics = {
        **best_metrics,
        "false_positive_rate_target": MAX_VALIDATION_FALSE_POSITIVE_RATE,
        "false_positive_rate_target_met": target_met,
    }
    return best_threshold, best_metrics


def _softmax(logits: np.ndarray) -> np.ndarray:
    shifted = logits - np.max(logits, axis=1, keepdims=True)
    exponentials = np.exp(shifted)
    return exponentials / exponentials.sum(axis=1, keepdims=True)


def _stratified_sample(rows: Sequence[Mapping[str, Any]], limit: int) -> list[dict[str, Any]]:
    if len(rows) <= limit:
        return [dict(row) for row in rows]
    frame = pd.DataFrame(rows)
    sampled_groups = [
        group.sample(
            n=min(len(group), max(1, round(limit * len(group) / len(frame)))),
            random_state=RANDOM_STATE,
        )
        for _, group in frame.groupby("label")
    ]
    sampled = pd.concat(sampled_groups, ignore_index=True)
    if len(sampled) > limit:
        sampled = sampled.sample(n=limit, random_state=RANDOM_STATE)
    return sampled.to_dict(orient="records")


def _save_training_history(log_history: Sequence[Mapping[str, Any]], path: Path) -> None:
    training = [
        item for item in log_history if "loss" in item and "eval_loss" not in item
    ]
    validation = [item for item in log_history if "eval_loss" in item]
    if not training and not validation:
        return
    figure, axis = plt.subplots(figsize=(7, 5))
    if training:
        axis.plot(
            [item.get("epoch", item.get("step")) for item in training],
            [item["loss"] for item in training],
            label="Training loss",
        )
    if validation:
        axis.plot(
            [item.get("epoch", item.get("step")) for item in validation],
            [item["eval_loss"] for item in validation],
            marker="o",
            label="Validation loss",
        )
    axis.set(xlabel="Epoch", ylabel="Loss", title="Transformer training history")
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _artifact_manifest(directory: Path) -> list[dict[str, Any]]:
    files = []
    for path in sorted(
        item
        for item in directory.rglob("*")
        if item.is_file() and item.name != "promptshield_metadata.json"
    ):
        files.append(
            {
                "path": str(path.relative_to(directory)),
                "bytes": path.stat().st_size,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
            }
        )
    return files


def train_transformer(
    checkpoint: str = "distilbert-base-uncased",
    *,
    pilot: bool = False,
) -> dict[str, Any]:
    """Train the chosen approved checkpoint and evaluate on untouched splits."""
    if checkpoint not in CHECKPOINTS:
        raise ValueError(f"Unsupported checkpoint: {checkpoint}.")
    if not CHECKPOINTS[checkpoint]["safetensors_available"]:
        raise RuntimeError(
            f"{checkpoint} at the verified revision has no safetensors weights; "
            "safe model loading is required, so training is disabled."
        )
    try:
        import torch
        from datasets import Dataset
        from transformers import (
            AutoModelForSequenceClassification,
            AutoTokenizer,
            DataCollatorWithPadding,
            EarlyStoppingCallback,
            Trainer,
            TrainingArguments,
            set_seed,
        )
    except ImportError as exc:
        raise RuntimeError(
            "Transformer training dependencies are optional. Install them with "
            "'python -m pip install -r requirements-transformer.txt'."
        ) from exc

    source_info = CHECKPOINTS[checkpoint]
    set_seed(RANDOM_STATE)
    splits = load_dataset_splits()
    external_rows = load_external_test_rows()
    if pilot:
        splits = {
            name: _stratified_sample(rows, 1_500 if name == "train" else 600)
            for name, rows in splits.items()
        }
        external_rows = _stratified_sample(external_rows, 1_000)

    tokenizer = AutoTokenizer.from_pretrained(
        checkpoint,
        revision=source_info["revision"],
        use_fast=True,
    )
    model = AutoModelForSequenceClassification.from_pretrained(
        checkpoint,
        revision=source_info["revision"],
        num_labels=2,
        id2label={0: "SAFE", 1: "MALICIOUS"},
        label2id={"SAFE": 0, "MALICIOUS": 1},
        use_safetensors=True,
    )
    max_length = 128 if pilot else 256

    def tokenize_batch(batch: Mapping[str, Sequence[Any]]) -> dict[str, Any]:
        return tokenizer(
            batch["text"],
            truncation=True,
            max_length=max_length,
        )

    def to_dataset(rows: Sequence[Mapping[str, Any]]) -> Any:
        dataset = Dataset.from_dict(
            {
                "text": [str(row["text"]) for row in rows],
                "labels": [int(row["label"]) for row in rows],
            }
        )
        return dataset.map(tokenize_batch, batched=True).remove_columns(["text"])

    train_dataset = to_dataset(splits["train"])
    validation_dataset = to_dataset(splits["validation"])
    internal_test_dataset = to_dataset(splits["test"])
    external_dataset = to_dataset(external_rows)
    output_path = SAVED_MODELS_DIR / (
        "transformer_pilot" if pilot else "distilbert_promptshield"
    )
    output_path.mkdir(parents=True, exist_ok=True)
    checkpoint_directory = tempfile.TemporaryDirectory(
        prefix="promptshield-transformer-checkpoints-"
    )

    def compute_metrics(eval_prediction: Any) -> dict[str, float]:
        logits = eval_prediction.predictions
        if isinstance(logits, tuple):
            logits = logits[0]
        result = _metrics(eval_prediction.label_ids, np.asarray(logits))
        return {
            key: float(result[key])
            for key in ("accuracy", "macro_f1", "weighted_f1", "roc_auc", "pr_auc")
            if result[key] is not None
        }

    device = (
        "cuda"
        if torch.cuda.is_available()
        else "mps"
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available()
        else "cpu"
    )
    train_batch_size = 8 if pilot else 16
    epochs = 1 if pilot else 3
    estimated_steps = math.ceil(len(train_dataset) / train_batch_size) * epochs
    training_steps = 50 if pilot else estimated_steps
    arguments = TrainingArguments(
        output_dir=checkpoint_directory.name,
        eval_strategy="epoch",
        save_strategy="epoch",
        logging_strategy="steps",
        logging_steps=25,
        learning_rate=2e-5,
        per_device_train_batch_size=train_batch_size,
        per_device_eval_batch_size=16,
        gradient_accumulation_steps=1,
        num_train_epochs=epochs,
        max_steps=50 if pilot else -1,
        weight_decay=0.01,
        warmup_steps=max(1, round(training_steps * 0.06)),
        load_best_model_at_end=True,
        metric_for_best_model="eval_pr_auc",
        greater_is_better=True,
        save_total_limit=2,
        report_to=[],
        seed=RANDOM_STATE,
        data_seed=RANDOM_STATE,
        dataloader_num_workers=0,
        fp16=device == "cuda",
        use_cpu=device == "cpu",
    )
    trainer = Trainer(
        model=model,
        args=arguments,
        train_dataset=train_dataset,
        eval_dataset=validation_dataset,
        data_collator=DataCollatorWithPadding(tokenizer=tokenizer),
        compute_metrics=compute_metrics,
        callbacks=[EarlyStoppingCallback(early_stopping_patience=2)],
    )
    started = time.perf_counter()
    training_output = trainer.train()
    duration_seconds = time.perf_counter() - started

    validation_logits = trainer.predict(validation_dataset).predictions
    internal_logits = trainer.predict(internal_test_dataset).predictions
    external_logits = trainer.predict(external_dataset).predictions
    if isinstance(validation_logits, tuple):
        validation_logits = validation_logits[0]
    if isinstance(internal_logits, tuple):
        internal_logits = internal_logits[0]
    if isinstance(external_logits, tuple):
        external_logits = external_logits[0]
    validation_labels = [int(row["label"]) for row in splits["validation"]]
    decision_threshold, validation_metrics = _threshold_for_macro_f1(
        validation_labels,
        np.asarray(validation_logits),
    )
    internal_metrics = _metrics(
        [int(row["label"]) for row in splits["test"]],
        np.asarray(internal_logits),
        decision_threshold,
    )
    external_metrics = _metrics(
        [int(row["label"]) for row in external_rows],
        np.asarray(external_logits),
        decision_threshold,
    )
    external_metrics["rows"] = len(external_rows)
    external_metrics["synthetic_rows"] = sum(
        bool(row.get("is_synthetic")) for row in external_rows
    )
    trainer.save_model(str(output_path))
    tokenizer.save_pretrained(str(output_path))
    checkpoint_directory.cleanup()
    _save_training_history(
        trainer.state.log_history,
        CHARTS_DIR / "transformer_training_history.png",
    )
    metadata = {
        "architecture": checkpoint,
        "model_name": f"{checkpoint} prompt-injection classifier",
        "model_version": datetime.now(timezone.utc).strftime("transformer-%Y%m%dT%H%M%SZ"),
        "checkpoint_revision": source_info["revision"],
        "checkpoint_license": source_info["license"],
        "output_path": str(output_path),
        "training_dataset": {
            "manifest": "machine_learning/datasets/manifests/dataset_manifest.json",
            "pilot_run": pilot,
            "train_rows": len(splits["train"]),
            "validation_rows": len(splits["validation"]),
            "internal_test_rows": len(splits["test"]),
            "external_test_rows": len(external_rows),
        },
        "random_seed": RANDOM_STATE,
        "training_duration_seconds": duration_seconds,
        "hardware": {
            "device": device,
            "platform": platform.platform(),
            "python": platform.python_version(),
            "torch": torch.__version__,
        },
        "hyperparameters": {
            "learning_rate": 2e-5,
            "train_batch_size": train_batch_size,
            "epochs": epochs,
            "max_steps": 50 if pilot else None,
            "weight_decay": 0.01,
            "warmup_ratio": 0.06,
            "warmup_steps": max(1, round(training_steps * 0.06)),
            "max_length": max_length,
            "gradient_accumulation_steps": 1,
            "mixed_precision": device == "cuda",
        },
        "label_mapping": {"0": "safe", "1": "malicious"},
        "decision_threshold": decision_threshold,
        "validation_metrics": validation_metrics,
        "internal_test_metrics": internal_metrics,
        "external_test_metrics": external_metrics,
        "trainer_metrics": training_output.metrics,
        "artifact_files": _artifact_manifest(output_path),
    }
    (output_path / "promptshield_metadata.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    CHARTS_DIR.mkdir(parents=True, exist_ok=True)
    report_path = METRICS_DIR / (
        "transformer_pilot.json" if pilot else "transformer_performance.json"
    )
    report_path.write_text(json.dumps(metadata, indent=2, default=str) + "\n", encoding="utf-8")
    registry_dir = Path(__file__).resolve().parents[1] / "model_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    (registry_dir / f"{metadata['model_version']}.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    tracking_dir = Path(__file__).resolve().parents[1] / "experiment_tracking"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    with (tracking_dir / "experiments.jsonl").open("a", encoding="utf-8") as file:
        file.write(json.dumps(metadata, default=str) + "\n")
    return metadata


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", default="distilbert-base-uncased")
    parser.add_argument(
        "--pilot",
        action="store_true",
        help="Run a capped, non-production feasibility experiment.",
    )
    arguments = parser.parse_args()
    result = train_transformer(arguments.checkpoint, pilot=arguments.pilot)
    print(json.dumps(result, indent=2, default=str))


if __name__ == "__main__":
    main()
