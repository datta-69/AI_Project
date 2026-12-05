"""Generate exploratory charts and summary statistics for the public dataset."""

from __future__ import annotations

import json
import re
from collections import Counter
from pathlib import Path
from typing import Any, Iterable, Mapping

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer

from machine_learning.configs import CHARTS_DIR, REPORTS_DIR
from machine_learning.configs.dataset_config import (
    DATASET_CONFIG,
    DATASET_ID,
    SPLIT_NAMES,
)
from machine_learning.src.data_loader import load_dataset_splits

LABEL_NAMES = {0: "Safe", 1: "Malicious"}
TOKEN_PATTERN = re.compile(r"\b[\w]+(?:['’][\w]+)?\b", re.UNICODE)


def tokenize_for_frequency(text: str) -> list[str]:
    """Lowercase and tokenize without removing instruction-related words."""
    return TOKEN_PATTERN.findall(text.lower())


def build_eda_summary(
    splits: Mapping[str, Iterable[Mapping[str, Any]]],
    top_n: int = 20,
) -> tuple[dict[str, Any], dict[str, pd.DataFrame]]:
    """Calculate dataset statistics and train-only frequent tokens."""
    missing_splits = set(SPLIT_NAMES).difference(splits)
    if missing_splits:
        raise ValueError(f"Missing dataset splits: {', '.join(sorted(missing_splits))}.")
    if top_n < 1:
        raise ValueError("top_n must be at least 1.")

    frames: dict[str, pd.DataFrame] = {}
    summary: dict[str, Any] = {
        "dataset_id": DATASET_ID,
        "configuration": DATASET_CONFIG,
        "label_mapping": {"0": "safe", "1": "malicious"},
        "text_frequency_scope": "train split only",
        "tokenization": (
            "Lowercased word tokens; no stop-word removal, so instruction-related "
            "terms, negations, and Unicode word characters remain."
        ),
        "tfidf_scope": "train split only; unigram TF-IDF, no stop-word removal",
        "splits": {},
    }

    for split_name in SPLIT_NAMES:
        frame = pd.DataFrame(list(splits[split_name]))
        required = {"text", "label", "category"}
        missing_fields = required.difference(frame.columns)
        if missing_fields:
            raise ValueError(
                f"Split {split_name!r} is missing fields: "
                f"{', '.join(sorted(missing_fields))}."
            )
        if frame.empty:
            raise ValueError(f"Dataset split {split_name!r} is empty.")

        valid_text = frame["text"].dropna().astype(str)
        token_lengths = valid_text.map(lambda text: len(text.split()))
        label_counts = frame["label"].value_counts(dropna=False)
        category_counts = frame["category"].value_counts(dropna=False)
        summary["splits"][split_name] = {
            "rows": int(len(frame)),
            "label_counts": {
                str(label): int(count) for label, count in label_counts.items()
            },
            "category_counts": {
                str(category): int(count)
                for category, count in category_counts.items()
            },
            "prompt_length_whitespace_tokens": {
                "non_missing_prompts": int(token_lengths.count()),
                "mean": float(token_lengths.mean()) if not token_lengths.empty else None,
                "median": float(token_lengths.median()) if not token_lengths.empty else None,
                "p95": (
                    float(token_lengths.quantile(0.95))
                    if not token_lengths.empty
                    else None
                ),
                "max": int(token_lengths.max()) if not token_lengths.empty else None,
            },
        }
        frames[split_name] = frame

    all_lengths = pd.concat(
        [
            frame["text"].dropna().astype(str).map(lambda text: len(text.split()))
            for frame in frames.values()
        ],
        ignore_index=True,
    )
    pooled_p95 = float(all_lengths.quantile(0.95))
    summary["length_chart"] = {
        "display_limit_tokens": pooled_p95,
        "prompts_above_display_limit_by_split": {
            split: int(
                (
                    frame["text"]
                    .dropna()
                    .astype(str)
                    .map(lambda text: len(text.split()))
                    > pooled_p95
                ).sum()
            )
            for split, frame in frames.items()
        },
        "note": (
            "The length histogram is zoomed to the pooled 95th percentile; "
            "longer prompts are counted here and omitted from the chart view."
        ),
    }

    tokens = Counter(
        token
        for text in frames["train"]["text"].dropna().astype(str)
        for token in tokenize_for_frequency(text)
    )
    summary["most_frequent_train_tokens"] = [
        {"token": token, "count": count}
        for token, count in sorted(tokens.items(), key=lambda item: (-item[1], item[0]))[
            :top_n
        ]
    ]
    train_text = frames["train"]["text"].dropna().astype(str)
    if not train_text.str.strip().any():
        raise ValueError("Training split has no non-empty prompt text.")
    vectorizer = TfidfVectorizer(
        lowercase=True,
        token_pattern=r"(?u)\b\w+\b",
        ngram_range=(1, 1),
        max_features=50_000,
    )
    matrix = vectorizer.fit_transform(train_text)
    train_labels = frames["train"].loc[train_text.index, "label"]
    safe_mask = train_labels.eq(0).to_numpy()
    malicious_mask = train_labels.eq(1).to_numpy()
    if not safe_mask.any() or not malicious_mask.any():
        raise ValueError("Training split must contain both safe and malicious labels.")
    mean_scores = (
        np.asarray(matrix[malicious_mask].mean(axis=0)).ravel()
        - np.asarray(matrix[safe_mask].mean(axis=0)).ravel()
    )
    feature_names = vectorizer.get_feature_names_out()
    top_features = sorted(
        zip(feature_names, mean_scores, strict=True),
        key=lambda item: (-abs(item[1]), item[0]),
    )[:top_n]
    summary["class_contrast_tfidf_train_features"] = [
        {"feature": feature, "malicious_minus_safe_mean_tfidf": float(score)}
        for feature, score in top_features
    ]
    return summary, frames


def create_visualizations(
    frames: Mapping[str, pd.DataFrame],
    output_dir: Path,
    top_features: list[dict[str, Any]],
) -> list[Path]:
    """Write class distribution, prompt length, and frequent-token charts."""
    output_dir.mkdir(parents=True, exist_ok=True)
    chart_paths: list[Path] = []

    fig, ax = plt.subplots(figsize=(8, 5))
    splits = list(SPLIT_NAMES)
    x_positions = list(range(len(splits)))
    width = 0.36
    for offset, label in enumerate((0, 1)):
        counts = [
            int((frames[split]["label"] == label).sum()) for split in splits
        ]
        bars = ax.bar(
            [x + (offset - 0.5) * width for x in x_positions],
            counts,
            width,
            label=LABEL_NAMES[label],
            color=("#36c2e6" if label == 0 else "#5576f6"),
        )
        ax.bar_label(bars, padding=3)
    ax.set_xticks(x_positions, splits)
    ax.set_ylabel("Number of prompts")
    ax.set_title("Safe and malicious examples by dataset split")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart_paths.append(output_dir / "class_distribution.png")
    fig.savefig(chart_paths[-1], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(8, 5))
    all_lengths = pd.concat(
        [
            frame["text"].dropna().astype(str).map(lambda text: len(text.split()))
            for frame in frames.values()
        ],
        ignore_index=True,
    )
    pooled_p95 = float(all_lengths.quantile(0.95))
    for split, frame in frames.items():
        lengths = frame["text"].dropna().astype(str).map(
            lambda text: len(text.split())
        )
        within_limit = lengths[lengths <= pooled_p95]
        outlier_count = int((lengths > pooled_p95).sum())
        ax.hist(
            within_limit,
            bins=40,
            alpha=0.5,
            label=f"{split} ({outlier_count} above limit omitted)",
            histtype="stepfilled",
        )
    ax.set_xlim(0, pooled_p95)
    ax.set_xlabel("Whitespace tokens per prompt (view through pooled 95th percentile)")
    ax.set_ylabel("Number of prompts")
    ax.set_title("Prompt length distribution (long prompts summarized separately)")
    ax.legend(frameon=False)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart_paths.append(output_dir / "prompt_length_distribution.png")
    fig.savefig(chart_paths[-1], dpi=160)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(10, 6))
    features = list(reversed(top_features))
    scores = [item["malicious_minus_safe_mean_tfidf"] for item in features]
    ax.barh(
        [_chart_feature_label(item["feature"]) for item in features],
        scores,
        color=["#5576f6" if score > 0 else "#36c2e6" for score in scores],
    )
    ax.axvline(0, color="#aeb9ca", linewidth=0.8)
    ax.set_xlabel("Malicious mean TF-IDF minus safe mean TF-IDF (train only)")
    ax.set_title("Class-contrasting TF-IDF features (not proof of malicious intent)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart_paths.append(output_dir / "training_tfidf_class_contrast.png")
    fig.savefig(chart_paths[-1], dpi=160)
    plt.close(fig)

    token_frequencies = Counter(
        token
        for text in frames["train"]["text"].dropna().astype(str)
        for token in tokenize_for_frequency(text)
    )
    most_frequent = sorted(
        token_frequencies.items(),
        key=lambda item: (-item[1], item[0]),
    )[:20]
    fig, ax = plt.subplots(figsize=(10, 7))
    labels = [_chart_feature_label(token) for token, _ in reversed(most_frequent)]
    counts = [count for _, count in reversed(most_frequent)]
    bars = ax.barh(labels, counts, color="#36c2e6")
    ax.bar_label(bars, padding=3, fontsize=8)
    ax.set_xlabel("Occurrences in training prompts")
    ax.set_title("Most frequent training tokens (no stop-word removal)")
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    chart_paths.append(output_dir / "training_word_frequency.png")
    fig.savefig(chart_paths[-1], dpi=160)
    plt.close(fig)

    return chart_paths


def _chart_feature_label(feature: str) -> str:
    """Render non-ASCII feature names as code points for portable chart fonts."""
    if feature.isascii():
        return feature
    return " ".join(f"U+{ord(character):04X}" for character in feature)


def main() -> None:
    output_dir = CHARTS_DIR
    splits = load_dataset_splits()
    summary, frames = build_eda_summary(splits)
    charts = create_visualizations(
        frames, output_dir, summary["class_contrast_tfidf_train_features"]
    )

    summary_path = REPORTS_DIR / "eda_summary.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2))
    print(f"\nSummary saved to {summary_path}")
    print("Charts:")
    for chart in charts:
        print(f"- {chart}")


if __name__ == "__main__":
    main()
