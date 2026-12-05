"""Train, compare, and evaluate classical prompt-screening models."""

from __future__ import annotations

import csv
import hashlib
import json
import platform
import time
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping, Sequence

import joblib
import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_curve,
    precision_recall_fscore_support,
    roc_auc_score,
    roc_curve,
)
from sklearn.model_selection import GridSearchCV, StratifiedGroupKFold, train_test_split
from sklearn.naive_bayes import MultinomialNB
from sklearn.pipeline import Pipeline
from sklearn.svm import LinearSVC

from machine_learning.configs import (
    CHARTS_DIR,
    CONFUSION_MATRICES_DIR,
    EVALUATION_DIR,
    METRICS_DIR,
    SAVED_MODELS_DIR,
)
from machine_learning.configs.model_config import (
    LABEL_NAMES,
    MAX_VALIDATION_FALSE_POSITIVE_RATE,
)
from machine_learning.src.data_loader import load_dataset_splits, load_external_test_rows
from machine_learning.src.dataset_audit import audit_splits
from machine_learning.src.feature_extraction import build_text_features
from machine_learning.src.preprocessing import normalize_prompt

RANDOM_STATE = 42
CV_FOLDS = 3
FEATURE_MODES = ("word", "char", "combined")
MODEL_FAMILIES = ("multinomial_nb", "logistic_regression", "linear_svm")
FOREST_MAX_TRAIN_ROWS = 15_000


def build_classical_pipeline(
    family: str,
    feature_mode: str,
    parameters: Mapping[str, Any] | None = None,
) -> Pipeline:
    """Build a sparse-text model with nonnegative TF-IDF features."""
    if family == "multinomial_nb":
        classifier = MultinomialNB()
    elif family == "logistic_regression":
        classifier = LogisticRegression(
            solver="liblinear",
            max_iter=1500,
            random_state=RANDOM_STATE,
        )
    elif family == "linear_svm":
        classifier = LinearSVC(
            random_state=RANDOM_STATE,
            max_iter=5000,
        )
    elif family == "random_forest":
        classifier = RandomForestClassifier(
            n_estimators=100,
            max_depth=28,
            min_samples_leaf=2,
            max_features="sqrt",
            class_weight="balanced_subsample",
            n_jobs=1,
            random_state=RANDOM_STATE,
        )
    else:
        raise ValueError(f"Unknown classical model family: {family}.")

    pipeline = Pipeline(
        [
            ("features", build_text_features(feature_mode)),
            ("classifier", classifier),
        ]
    )
    if parameters:
        pipeline.set_params(**parameters)
    return pipeline


def _arrays(rows: Sequence[Mapping[str, Any]]) -> tuple[list[str], np.ndarray]:
    texts = [normalize_prompt(str(row["text"])) for row in rows]
    labels = np.asarray([int(row["label"]) for row in rows], dtype=np.int8)
    return texts, labels


def _groups(rows: Sequence[Mapping[str, Any]]) -> np.ndarray:
    return np.asarray(
        [str(row.get("group_id") or row.get("duplicate_group_id") or index)
         for index, row in enumerate(rows)],
        dtype=object,
    )


def _scores(estimator: Any, texts: Sequence[str]) -> np.ndarray:
    if hasattr(estimator, "predict_proba"):
        probabilities = estimator.predict_proba(texts)
        classes = list(estimator.classes_)
        return np.asarray(probabilities)[:, classes.index(1)]
    decisions = np.asarray(estimator.decision_function(texts))
    classes = list(estimator.classes_)
    return decisions if classes.index(1) == 1 else -decisions


def _predict_at_threshold(
    estimator: Any,
    texts: Sequence[str],
    scores: np.ndarray,
    threshold: float | None = None,
) -> np.ndarray:
    if threshold is None:
        return np.asarray(estimator.predict(texts), dtype=np.int8)
    return (scores >= threshold).astype(np.int8)


def calculate_metrics(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    positive_scores: Sequence[float] | None = None,
) -> dict[str, Any]:
    """Compute binary metrics and fixed-order confusion values."""
    y_true_array = np.asarray(y_true, dtype=np.int8)
    y_pred_array = np.asarray(y_pred, dtype=np.int8)
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true_array,
        y_pred_array,
        labels=[0, 1],
        zero_division=0,
    )
    matrix = confusion_matrix(y_true_array, y_pred_array, labels=[0, 1])
    tn, fp, fn, tp = (int(value) for value in matrix.ravel())
    metrics: dict[str, Any] = {
        "accuracy": float(accuracy_score(y_true_array, y_pred_array)),
        "precision": float(precision[1]),
        "recall": float(recall[1]),
        "f1": float(f1[1]),
        "macro_f1": float(f1_score(y_true_array, y_pred_array, average="macro")),
        "weighted_f1": float(f1_score(y_true_array, y_pred_array, average="weighted")),
        "false_positive_rate": float(fp / (fp + tn)) if fp + tn else None,
        "false_negative_rate": float(fn / (fn + tp)) if fn + tp else None,
        "confusion_matrix": matrix.tolist(),
        "classification_report": classification_report(
            y_true_array,
            y_pred_array,
            labels=[0, 1],
            target_names=["safe", "malicious"],
            zero_division=0,
            output_dict=True,
        ),
        "per_class": {
            LABEL_NAMES[index].lower(): {
                "precision": float(precision[index]),
                "recall": float(recall[index]),
                "f1": float(f1[index]),
                "support": int(support[index]),
            }
            for index in range(2)
        },
    }
    if positive_scores is not None and len(set(y_true_array.tolist())) == 2:
        metrics["roc_auc"] = float(roc_auc_score(y_true_array, positive_scores))
        metrics["pr_auc"] = float(average_precision_score(y_true_array, positive_scores))
    else:
        metrics["roc_auc"] = None
        metrics["pr_auc"] = None
    return metrics


def _group_cv(rows: Sequence[Mapping[str, Any]]) -> list[tuple[np.ndarray, np.ndarray]]:
    _, labels = _arrays(rows)
    groups = _groups(rows)
    splitter = StratifiedGroupKFold(
        n_splits=CV_FOLDS,
        shuffle=True,
        random_state=RANDOM_STATE,
    )
    return list(splitter.split(np.zeros(len(labels)), labels, groups))


def _candidate_parameters(family: str, feature_mode: str) -> list[dict[str, Any]]:
    classifier_key = "classifier__"
    if family == "multinomial_nb":
        candidates = [
            {classifier_key + "alpha": 0.25, classifier_key + "fit_prior": True},
            {classifier_key + "alpha": 1.0, classifier_key + "fit_prior": True},
            {classifier_key + "alpha": 2.0, classifier_key + "fit_prior": False},
        ]
    elif family in {"logistic_regression", "linear_svm"}:
        candidates = [
            {classifier_key + "C": 0.5},
            {classifier_key + "C": 1.0},
            {classifier_key + "C": 2.0},
        ]
    elif family == "random_forest":
        return [
            {
                classifier_key + "max_depth": depth,
                classifier_key + "min_samples_leaf": leaf,
            }
            for depth, leaf in ((20, 2), (28, 2), (28, 4))
        ]
    else:
        raise ValueError(f"Unknown classical model family: {family}.")

    feature_prefix = "features__"
    if feature_mode == "word":
        feature_options = [
            {"ngram_range": (1, 1), "max_features": 30_000, "min_df": 2},
            {"ngram_range": (1, 2), "max_features": 50_000, "min_df": 2},
            {"ngram_range": (1, 2), "max_features": 35_000, "min_df": 3},
        ]
        feature_keys = ("ngram_range", "max_features", "min_df")
    elif feature_mode == "char":
        feature_options = [
            {"ngram_range": (2, 5), "max_features": 40_000, "min_df": 2},
            {"ngram_range": (3, 5), "max_features": 80_000, "min_df": 2},
            {"ngram_range": (3, 6), "max_features": 50_000, "min_df": 3},
        ]
        feature_keys = ("ngram_range", "max_features", "min_df")
    else:
        feature_options = [
            {
                "word__ngram_range": (1, 1),
                "word__max_features": 30_000,
                "char__ngram_range": (3, 5),
                "char__max_features": 40_000,
            },
            {
                "word__ngram_range": (1, 2),
                "word__max_features": 50_000,
                "char__ngram_range": (3, 5),
                "char__max_features": 80_000,
            },
            {
                "word__ngram_range": (1, 2),
                "word__max_features": 35_000,
                "char__ngram_range": (2, 5),
                "char__max_features": 40_000,
            },
        ]
        feature_keys = tuple(feature_options[0])

    params: list[dict[str, Any]] = []
    for candidate_index, classifier_parameters in enumerate(candidates):
        parameters = dict(classifier_parameters)
        feature_options_for_candidate = feature_options[candidate_index]
        for key in feature_keys:
            parameters[feature_prefix + key] = feature_options_for_candidate[key]
        params.append(parameters)
    return params


def _tune_selected_model(
    family: str,
    feature_mode: str,
    train_rows: Sequence[Mapping[str, Any]],
) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    texts, labels = _arrays(train_rows)
    parameters = _candidate_parameters(family, feature_mode)
    search = GridSearchCV(
        build_classical_pipeline(family, feature_mode),
        param_grid=[{key: [value] for key, value in item.items()} for item in parameters],
        scoring="average_precision",
        cv=_group_cv(train_rows),
        refit=False,
        n_jobs=1,
        return_train_score=False,
    )
    search.fit(texts, labels)
    candidates = [
        {
            "parameters": parameter_set,
            "mean_cv_pr_auc": float(search.cv_results_["mean_test_score"][index]),
        }
        for index, parameter_set in enumerate(search.cv_results_["params"])
    ]
    best_index = max(
        range(len(candidates)),
        key=lambda index: (
            candidates[index]["mean_cv_pr_auc"],
            -index,
        ),
    )
    return candidates[best_index]["parameters"], candidates


def _threshold_for_macro_f1(
    y_true: np.ndarray,
    scores: np.ndarray,
) -> tuple[float, dict[str, Any]]:
    y_true = np.asarray(y_true, dtype=np.int8)
    scores = np.asarray(scores, dtype=float)
    thresholds = list(np.linspace(0.1, 0.9, 81)) + [1.0]
    benign_scores = np.sort(scores[y_true == 0])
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
        predicted = (scores >= threshold).astype(np.int8)
        metrics = calculate_metrics(y_true, predicted, scores)
        ranking = (
            metrics["macro_f1"],
            metrics["per_class"]["malicious"]["recall"],
            -metrics["false_positive_rate"],
        )
        candidates.append((float(threshold), metrics, ranking))
    eligible = [
        candidate
        for candidate in candidates
        if candidate[1]["false_positive_rate"] <= MAX_VALIDATION_FALSE_POSITIVE_RATE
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


def _latency_metrics(estimator: Any, texts: Sequence[str]) -> dict[str, float]:
    sample = list(texts[: min(500, len(texts))])
    if not sample:
        return {"sample_size": 0, "p50_ms": 0.0, "p95_ms": 0.0}
    durations: list[float] = []
    for text in sample:
        started = time.perf_counter()
        if hasattr(estimator, "predict_proba"):
            estimator.predict_proba([text])
        else:
            estimator.decision_function([text])
        durations.append((time.perf_counter() - started) * 1000)
    return {
        "sample_size": len(sample),
        "p50_ms": float(np.percentile(durations, 50)),
        "p95_ms": float(np.percentile(durations, 95)),
    }


def _save_confusion_matrix(matrix: Sequence[Sequence[int]], title: str, path: Path) -> None:
    figure, axis = plt.subplots(figsize=(5, 4))
    image = axis.imshow(matrix, cmap="Blues")
    figure.colorbar(image, ax=axis, fraction=0.046, pad=0.04)
    axis.set(
        xticks=(0, 1),
        yticks=(0, 1),
        xticklabels=LABEL_NAMES,
        yticklabels=LABEL_NAMES,
        xlabel="Predicted label",
        ylabel="True label",
        title=title,
    )
    midpoint = max(max(row) for row in matrix) / 2
    for row_index, row in enumerate(matrix):
        for column_index, value in enumerate(row):
            axis.text(
                column_index,
                row_index,
                str(value),
                ha="center",
                va="center",
                color="white" if value > midpoint else "#14213d",
            )
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)


def _save_metric_charts(
    results: Mapping[str, Mapping[str, Any]],
    path: Path,
) -> None:
    names = list(results)
    metrics = ("pr_auc", "macro_f1", "weighted_f1")
    positions = np.arange(len(names))
    width = 0.25
    figure, axis = plt.subplots(figsize=(12, 6))
    for offset, metric in enumerate(metrics):
        values = [results[name].get(metric) or 0.0 for name in names]
        axis.bar(
            positions + (offset - 1) * width,
            values,
            width,
            label=metric.replace("_", " ").upper(),
        )
    axis.set(
        xticks=positions,
        xticklabels=[name.replace("_", "\n") for name in names],
        ylim=(0, 1.08),
        ylabel="Score",
        title="Internal test model comparison",
    )
    axis.legend(frameon=False)
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path, dpi=160)
    plt.close(figure)
    latency_values = [
        results[name].get("latency_ms", {}).get("p50_ms", 0.0) for name in names
    ]
    figure, axis = plt.subplots(figsize=(12, 5))
    bars = axis.bar(positions, latency_values, color="#3ed2df")
    axis.bar_label(bars, fmt="%.2f", padding=3)
    axis.set(
        xticks=positions,
        xticklabels=[name.replace("_", "\n") for name in names],
        ylabel="Milliseconds per prompt (p50)",
        title="Internal test inference latency",
    )
    axis.spines[["top", "right"]].set_visible(False)
    figure.tight_layout()
    figure.savefig(path.with_name("latency_comparison.png"), dpi=160)
    plt.close(figure)


def _save_curves(
    y_true: np.ndarray,
    scores: np.ndarray,
    name: str,
    charts_dir: Path,
) -> None:
    precision, recall, _ = precision_recall_curve(y_true, scores)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(recall, precision, color="#3867d6")
    axis.set(
        xlabel="Recall",
        ylabel="Precision",
        title=f"{name}: precision-recall",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    figure.tight_layout()
    figure.savefig(charts_dir / "best_model_precision_recall.png", dpi=160)
    plt.close(figure)

    fpr, tpr, _ = roc_curve(y_true, scores)
    figure, axis = plt.subplots(figsize=(6, 5))
    axis.plot(fpr, tpr, color="#2d9cdb")
    axis.plot([0, 1], [0, 1], linestyle="--", color="#777")
    axis.set(
        xlabel="False-positive rate",
        ylabel="True-positive rate",
        title=f"{name}: ROC",
        xlim=(0, 1),
        ylim=(0, 1.02),
    )
    figure.tight_layout()
    figure.savefig(charts_dir / "best_model_roc.png", dpi=160)
    plt.close(figure)


def _external_metrics(
    estimator: Any,
    threshold: float,
    rows: Sequence[Mapping[str, Any]],
    *,
    group_field: str = "external_config",
) -> dict[str, Any]:
    grouped: dict[str, list[Mapping[str, Any]]] = defaultdict(list)
    for row in rows:
        group_value = row.get(group_field)
        if not group_value and group_field == "external_config":
            group_value = row.get("dataset_id")
        if not group_value:
            group_value = "unknown"
        group_name = str(group_value).strip()
        if group_name.casefold() in {"", "nan", "none"}:
            group_name = "unknown"
        grouped[group_name].append(row)
    report: dict[str, Any] = {}
    for source, source_rows in sorted(grouped.items()):
        texts, labels = _arrays(source_rows)
        scores = _scores(estimator, texts)
        predictions = (scores >= threshold).astype(np.int8)
        metrics = calculate_metrics(labels, predictions, scores)
        metrics["rows"] = len(source_rows)
        metrics["synthetic_rows"] = sum(bool(row.get("is_synthetic")) for row in source_rows)
        report[source] = metrics
    return report


def _write_metrics_csv(results: Mapping[str, Mapping[str, Any]], path: Path) -> None:
    columns = (
        "model",
        "accuracy",
        "precision",
        "recall",
        "f1",
        "macro_f1",
        "weighted_f1",
        "roc_auc",
        "pr_auc",
        "false_positive_rate",
        "false_negative_rate",
        "p50_latency_ms",
        "p95_latency_ms",
        "model_size_bytes",
    )
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for name, result in results.items():
            latency = result.get("latency_ms", {})
            writer.writerow(
                {
                    "model": name,
                    **{key: result.get(key) for key in columns[1:11]},
                    "p50_latency_ms": latency.get("p50_ms"),
                    "p95_latency_ms": latency.get("p95_ms"),
                    "model_size_bytes": result.get("model_size_bytes"),
                }
            )


def train_and_evaluate(
    splits: Mapping[str, Any] | None = None,
    external_rows: Sequence[Mapping[str, Any]] | None = None,
    models_dir: Path | None = None,
    reports_dir: Path | None = None,
    figures_dir: Path | None = None,
    confusion_matrices_dir: Path | None = None,
) -> dict[str, Any]:
    """Compare candidates on validation, then evaluate selected models on holdouts."""
    splits = splits or load_dataset_splits()
    external_rows = list(external_rows) if external_rows is not None else load_external_test_rows()
    models_dir = models_dir or SAVED_MODELS_DIR
    reports_dir = reports_dir or METRICS_DIR
    figures_dir = figures_dir or CHARTS_DIR
    confusion_matrices_dir = confusion_matrices_dir or CONFUSION_MATRICES_DIR

    audit = audit_splits(splits)
    if any(audit["group_overlap"].values()) or any(audit["exact_text_overlap"].values()):
        raise ValueError("Dataset split leakage detected; refusing to train.")
    train_rows = list(splits["train"])
    validation_rows = list(splits["validation"])
    test_rows = list(splits["test"])
    train_texts, train_labels = _arrays(train_rows)
    validation_texts, validation_labels = _arrays(validation_rows)
    test_texts, test_labels = _arrays(test_rows)
    validation_results: dict[str, dict[str, Any]] = {}
    fitted_models: dict[str, Pipeline] = {}

    for feature_mode in FEATURE_MODES:
        for family in MODEL_FAMILIES:
            name = f"{family}_{feature_mode}"
            pipeline = build_classical_pipeline(family, feature_mode)
            pipeline.fit(train_texts, train_labels)
            scores = _scores(pipeline, validation_texts)
            predictions = _predict_at_threshold(pipeline, validation_texts, scores)
            validation_results[name] = calculate_metrics(
                validation_labels,
                predictions,
                scores,
            )
            fitted_models[name] = pipeline

    forest_name = "random_forest_word"
    forest_indices, _ = train_test_split(
        np.arange(len(train_labels)),
        train_size=min(FOREST_MAX_TRAIN_ROWS, len(train_labels)),
        random_state=RANDOM_STATE,
        stratify=train_labels,
    )
    forest = build_classical_pipeline("random_forest", "word")
    forest.fit(
        [train_texts[index] for index in forest_indices],
        train_labels[forest_indices],
    )
    forest_scores = _scores(forest, validation_texts)
    validation_results[forest_name] = calculate_metrics(
        validation_labels,
        _predict_at_threshold(forest, validation_texts, forest_scores),
        forest_scores,
    )
    fitted_models[forest_name] = forest

    selected_name = max(
        validation_results,
        key=lambda name: (
            validation_results[name]["pr_auc"] or 0.0,
            validation_results[name]["macro_f1"],
            validation_results[name]["per_class"]["malicious"]["recall"],
        ),
    )
    family, feature_mode = selected_name.rsplit("_", 1)
    if family == "random_forest_word":
        family, feature_mode = "random_forest", "word"
    selected_parameters, tuning_candidates = _tune_selected_model(
        family,
        feature_mode,
        train_rows,
    )
    calibration_cv = _group_cv(train_rows)
    calibrated_for_threshold = CalibratedClassifierCV(
        estimator=build_classical_pipeline(family, feature_mode, selected_parameters),
        method="sigmoid",
        cv=calibration_cv,
        ensemble=False,
    )
    calibrated_for_threshold.fit(train_texts, train_labels)
    calibrated_validation_scores = _scores(calibrated_for_threshold, validation_texts)
    decision_threshold, selected_validation_metrics = _threshold_for_macro_f1(
        validation_labels,
        calibrated_validation_scores,
    )
    for candidate in tuning_candidates:
        candidate["validation_metrics"] = (
            selected_validation_metrics
            if candidate["parameters"] == selected_parameters
            else None
        )

    final_rows = train_rows + validation_rows
    final_texts, final_labels = _arrays(final_rows)
    final_calibration_cv = _group_cv(final_rows)
    final_model = CalibratedClassifierCV(
        estimator=build_classical_pipeline(family, feature_mode, selected_parameters),
        method="sigmoid",
        cv=final_calibration_cv,
        ensemble=False,
    )
    final_model.fit(final_texts, final_labels)

    models_dir.mkdir(parents=True, exist_ok=True)
    reports_dir.mkdir(parents=True, exist_ok=True)
    figures_dir.mkdir(parents=True, exist_ok=True)
    confusion_matrices_dir.mkdir(parents=True, exist_ok=True)
    model_metrics: dict[str, dict[str, Any]] = {}
    artifact_paths: dict[str, str] = {}
    for name, estimator in fitted_models.items():
        scores = _scores(estimator, test_texts)
        predictions = _predict_at_threshold(estimator, test_texts, scores)
        metrics = calculate_metrics(test_labels, predictions, scores)
        metrics["latency_ms"] = _latency_metrics(estimator, test_texts)
        model_metrics[name] = metrics
        _save_confusion_matrix(
            metrics["confusion_matrix"],
            f"{name.replace('_', ' ').title()} · internal test",
            confusion_matrices_dir / f"confusion_matrix_{name}.png",
        )

    final_test_scores = _scores(final_model, test_texts)
    final_test_predictions = (final_test_scores >= decision_threshold).astype(np.int8)
    final_test_metrics = calculate_metrics(
        test_labels,
        final_test_predictions,
        final_test_scores,
    )
    best_model_path = models_dir / "best_model.joblib"
    joblib.dump(final_model, best_model_path, compress=3)
    final_test_metrics["latency_ms"] = _latency_metrics(final_model, test_texts)
    final_test_metrics["model_size_bytes"] = best_model_path.stat().st_size
    model_metrics["calibrated_best_model"] = final_test_metrics
    artifact_paths["calibrated_best_model"] = str(best_model_path)
    _save_confusion_matrix(
        final_test_metrics["confusion_matrix"],
        "Calibrated best model · internal test",
        confusion_matrices_dir / "confusion_matrix_calibrated_best_model.png",
    )
    _save_metric_charts(model_metrics, figures_dir / "model_comparison.png")
    _save_curves(
        test_labels,
        final_test_scores,
        "Calibrated best model · internal test",
        figures_dir,
    )

    external_report = _external_metrics(final_model, decision_threshold, external_rows)
    language_report = _external_metrics(
        final_model,
        decision_threshold,
        external_rows,
        group_field="language_detected",
    )
    external_texts, external_labels = _arrays(external_rows)
    external_scores = _scores(final_model, external_texts)
    external_metrics = calculate_metrics(
        external_labels,
        (external_scores >= decision_threshold).astype(np.int8),
        external_scores,
    )
    external_metrics["rows"] = len(external_rows)
    external_metrics["source_wise"] = external_report
    external_metrics["language_wise"] = language_report
    external_metrics["synthetic_rows"] = sum(
        bool(row.get("is_synthetic")) for row in external_rows
    )

    digest = hashlib.sha256(best_model_path.read_bytes()).hexdigest()
    model_version = datetime.now(timezone.utc).strftime("classical-%Y%m%dT%H%M%SZ")
    metadata = {
        "architecture": f"CalibratedClassifierCV({family}, {feature_mode} TF-IDF)",
        "model_name": f"Calibrated {family.replace('_', ' ').title()} ({feature_mode})",
        "model_version": model_version,
        "artifact_path": str(best_model_path),
        "artifact_sha256": digest,
        "created_at": datetime.now(timezone.utc).isoformat(),
        "test_evaluation_key": "calibrated_best_model",
        "training_dataset": {
            "description": "Pinned combined training and validation splits",
            "train_rows": len(train_rows),
            "validation_rows": len(validation_rows),
            "internal_test_rows": len(test_rows),
            "external_test_rows": len(external_rows),
            "manifest": "machine_learning/datasets/manifests/dataset_manifest.json",
        },
        "random_seed": RANDOM_STATE,
        "hyperparameters": {
            "family": family,
            "feature_mode": feature_mode,
            "selected": selected_parameters,
            "calibration": "sigmoid",
            "calibration_folds": CV_FOLDS,
            "decision_threshold": decision_threshold,
        },
        "label_mapping": {"0": "safe", "1": "malicious"},
        "preprocessing": {
            "text": "existing prompt normalization plus sparse word/character TF-IDF",
            "source_prompt_text_preserved": True,
        },
        "validation_metrics": selected_validation_metrics,
        "internal_test_metrics": final_test_metrics,
        "external_test_metrics": external_metrics,
        "hardware": {
            "platform": platform.platform(),
            "python": platform.python_version(),
        },
    }
    registry_dir = Path(__file__).resolve().parents[1] / "model_registry"
    registry_dir.mkdir(parents=True, exist_ok=True)
    (registry_dir / "production_model.json").write_text(
        json.dumps(metadata, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    tracking_dir = Path(__file__).resolve().parents[1] / "experiment_tracking"
    tracking_dir.mkdir(parents=True, exist_ok=True)
    with (tracking_dir / "experiments.jsonl").open("a", encoding="utf-8") as log:
        log.write(json.dumps(metadata, default=str) + "\n")

    report = {
        "dataset": {
            "internal_split_rows": audit["split_rows"],
            "internal_label_counts": audit["label_counts"],
            "group_overlap": audit["group_overlap"],
            "exact_text_overlap": audit["exact_text_overlap"],
            "external_rows": len(external_rows),
            "external_label_counts": {
                str(label): int(count)
                for label, count in zip(*np.unique(external_labels, return_counts=True), strict=True)
            },
        },
        "training": {
            "validation_baselines": validation_results,
            "selected_model_by_validation_pr_auc": selected_name,
            "selected_model_by_validation_macro_f1": selected_name,
            "final_fit_splits": ["train", "validation"],
            "random_seed": RANDOM_STATE,
            "cv": "StratifiedGroupKFold",
            "cv_folds": CV_FOLDS,
            "random_forest_training_rows": len(forest_indices),
        },
        "tuning": {
            "method": "Three-candidate grid; group-aware CV on train, PR-AUC selection",
            "selection_metric": (
                "validation macro-F1 subject to false-positive rate <= "
                f"{MAX_VALIDATION_FALSE_POSITIVE_RATE:.0%}; unconstrained fallback "
                "is reported if the target is unachievable"
            ),
            "selected_parameters": selected_parameters,
            "selected_validation_metrics": selected_validation_metrics,
            "decision_threshold": decision_threshold,
            "false_positive_rate_target": MAX_VALIDATION_FALSE_POSITIVE_RATE,
            "candidates": tuning_candidates,
        },
        "test_evaluation": model_metrics,
        "external_evaluation": external_metrics,
        "model_artifacts": artifact_paths,
        "production_model": metadata,
        "limitations": [
            "The supplied training labels are binary; reliable multiclass attack labels are not available across sources.",
            "External results are aggregated across heterogeneous sources and also reported per configuration.",
            "The external suite contains synthetic data; synthetic and non-synthetic source counts are recorded.",
            "The Random Forest baseline uses a stratified 15,000-row cap for resource control.",
            "TF-IDF explanations indicate learned associations, not intent or proof of maliciousness.",
            "Calibration and threshold selection use the validation split; final test sets are not used for model selection.",
        ],
    }
    (reports_dir / "model_performance.json").write_text(
        json.dumps(report, indent=2, default=str) + "\n",
        encoding="utf-8",
    )
    _write_metrics_csv(model_metrics, reports_dir / "model_comparison.csv")
    _write_metrics_csv(
        {"external_test": external_metrics},
        reports_dir / "external_test_metrics.csv",
    )
    with (reports_dir / "source_wise_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        columns = (
            "source",
            "rows",
            "synthetic_rows",
            "accuracy",
            "precision",
            "recall",
            "f1",
            "macro_f1",
            "roc_auc",
            "pr_auc",
            "false_positive_rate",
            "false_negative_rate",
        )
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for source, metrics in external_report.items():
            writer.writerow({"source": source, **{key: metrics.get(key) for key in columns[1:]}})
    with (reports_dir / "language_wise_metrics.csv").open(
        "w", newline="", encoding="utf-8"
    ) as file:
        writer = csv.DictWriter(file, fieldnames=columns)
        writer.writeheader()
        for language, metrics in language_report.items():
            writer.writerow(
                {"source": language, **{key: metrics.get(key) for key in columns[1:]}}
            )
    return report


def main() -> None:
    report = train_and_evaluate()
    print(json.dumps(report, indent=2, default=str))
    print(f"\nMetrics and artifacts are saved under {EVALUATION_DIR}.")


if __name__ == "__main__":
    main()
