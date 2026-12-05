"""Export pinned sources to a canonical, provenance-preserving CSV schema."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import pandas as pd
from datasets import Dataset

from machine_learning.configs import (
    COMBINED_DATA_DIR,
    MANIFESTS_DIR,
    PROCESSED_DATA_DIR,
    PROJECT_ROOT,
    RAW_DATA_DIR,
)
from machine_learning.configs.dataset_sources import DATASET_SOURCES, HORIZON_CONFIGS
from machine_learning.src.dataset_validator import (
    CANONICAL_COLUMNS,
    assign_duplicate_groups,
    canonicalize_frame,
    normalize_duplicate_key,
)

SOURCE_BY_SLUG = {source["slug"]: source for source in DATASET_SOURCES}


def _snapshot_path(slug: str) -> Path:
    source = SOURCE_BY_SLUG[slug]
    return RAW_DATA_DIR / slug / source["revision"]


def _load_safeguard_split(split: str) -> pd.DataFrame:
    path = _snapshot_path("safeguard") / "data" / split / "data-00000-of-00001.arrow"
    if not path.is_file():
        raise FileNotFoundError(f"SafeGuard source file is missing: {path}")
    return Dataset.from_file(str(path)).to_pandas()


def _source_split_frames() -> dict[str, dict[str, pd.DataFrame]]:
    neuralchemy_root = _snapshot_path("neuralchemy") / "core"
    s_labs_root = _snapshot_path("s_labs") / "data"
    neuralchemy = {
        path.name.split("-", maxsplit=1)[0]: pd.read_parquet(path)
        for path in neuralchemy_root.glob("*.parquet")
    }
    s_labs = {
        path.stem: pd.read_csv(path)
        for path in s_labs_root.glob("*.csv")
    }
    safeguard = {
        split: _load_safeguard_split(split)
        for split in ("train", "validation", "test")
    }
    return {
        "neuralchemy": neuralchemy,
        "s_labs": s_labs,
        "safeguard": safeguard,
    }


def _prepare_one(
    frame: pd.DataFrame,
    *,
    source: dict[str, Any],
    source_split: str,
    split: str,
    external_config: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    canonical, report = canonicalize_frame(
        frame,
        dataset_id=source["dataset_id"],
        revision=source["revision"],
        license_name=source["license"],
        source_split=source_split,
        split=split,
        external_config=external_config,
    )
    report.update(
        {
            "dataset_id": source["dataset_id"],
            "source_split": source_split,
            "split": split,
            "external_config": external_config,
        }
    )
    return canonical, report


def _write_source_csv(frame: pd.DataFrame, relative_path: Path) -> None:
    path = PROCESSED_DATA_DIR / relative_path
    path.parent.mkdir(parents=True, exist_ok=True)
    frame.to_csv(path, index=False, encoding="utf-8")


def _write_combined_splits(
    internal_splits: dict[str, list[pd.DataFrame]],
    external_frames: list[pd.DataFrame],
) -> dict[str, Any]:
    """Create exclusive leakage-aware datasets; evaluation rows win conflicts."""
    split_names = ("train", "validation", "internal_test")
    frames = [
        frame
        for split_name in split_names
        for frame in internal_splits[split_name]
    ] + external_frames
    combined = pd.concat(frames, ignore_index=True)
    if combined.empty:
        raise ValueError("No valid examples were available for combined datasets.")

    group_ids, duplicate_report = assign_duplicate_groups(
        combined["text"].astype(str).tolist()
    )
    combined["duplicate_group_id"] = group_ids
    combined["normalized_exact_key"] = combined["text"].map(
        normalize_duplicate_key
    )
    exact_label_counts = combined.groupby("normalized_exact_key")["label"].nunique()
    conflicting_exact_keys = set(exact_label_counts[exact_label_counts > 1].index)
    conflicting_rows = int(
        combined["normalized_exact_key"].isin(conflicting_exact_keys).sum()
    )
    candidates = combined.loc[
        ~combined["normalized_exact_key"].isin(conflicting_exact_keys)
    ].copy()
    candidates["split_priority"] = candidates["split"].map(
        {"external": 4, "internal_test": 3, "validation": 2, "train": 1}
    )
    group_priorities = candidates.groupby("duplicate_group_id")[
        "split_priority"
    ].transform("max")
    priority_selected = candidates.loc[
        candidates["split_priority"] == group_priorities
    ]
    selected = (
        priority_selected.sort_values(
            ["split", "normalized_exact_key", "dataset_id", "source_record_id"],
            ascending=[True, True, True, True],
            kind="mergesort",
        )
        .drop_duplicates(["split", "normalized_exact_key"], keep="first")
        .drop(columns=["split_priority", "normalized_exact_key"])
    )

    output_paths = {
        "train": "training_dataset.csv",
        "validation": "validation_dataset.csv",
        "internal_test": "internal_test_dataset.csv",
        "external": "external_test_dataset.csv",
    }
    summary: dict[str, Any] = {
        "duplicate_grouping": duplicate_report,
        "rows_before_conflict_removal": int(len(combined)),
        "conflicting_exact_text_groups_excluded": len(conflicting_exact_keys),
        "conflicting_rows_excluded": conflicting_rows,
        "rows_removed_to_keep_near_duplicate_groups_in_one_split": int(
            len(candidates) - len(priority_selected)
        ),
        "exact_duplicate_rows_removed_within_selected_split": int(
            len(priority_selected) - len(selected)
        ),
        "split_priority": ["external", "internal_test", "validation", "train"],
        "splits": {},
        "cross_split_duplicate_group_overlap": {},
    }
    split_frames: dict[str, pd.DataFrame] = {}
    COMBINED_DATA_DIR.mkdir(parents=True, exist_ok=True)
    for split_name, filename in output_paths.items():
        frame = selected.loc[selected["split"] == split_name].copy()
        if frame.empty:
            raise ValueError(f"Combined split {split_name!r} contains no rows.")
        frame = frame.loc[:, [*CANONICAL_COLUMNS, "duplicate_group_id"]]
        frame.to_csv(COMBINED_DATA_DIR / filename, index=False, encoding="utf-8")
        split_frames[split_name] = frame
        summary["splits"][split_name] = {
            "path": str((COMBINED_DATA_DIR / filename).relative_to(PROJECT_ROOT)),
            "rows": int(len(frame)),
            "labels": {
                str(label): int(count)
                for label, count in frame["label"].value_counts().sort_index().items()
            },
            "synthetic_rows": int(frame["is_synthetic"].sum()),
            "dataset_counts": {
                str(dataset): int(count)
                for dataset, count in frame["dataset_id"].value_counts().items()
            },
            "external_config_counts": {
                str(config): int(count)
                for config, count in frame["external_config"].value_counts().items()
                if config
            },
        }

    for left, right in (
        ("train", "validation"),
        ("train", "internal_test"),
        ("train", "external"),
        ("validation", "internal_test"),
        ("validation", "external"),
        ("internal_test", "external"),
    ):
        left_groups = set(split_frames[left]["duplicate_group_id"])
        right_groups = set(split_frames[right]["duplicate_group_id"])
        summary["cross_split_duplicate_group_overlap"][
            f"{left}_vs_{right}"
        ] = len(left_groups & right_groups)
    return summary


def prepare_public_datasets() -> dict[str, Any]:
    """Create per-source cleaned exports and actual schema/statistics reports."""
    split_frames = _source_split_frames()
    download_manifest_path = MANIFESTS_DIR / "dataset_manifest.json"
    download_manifest = (
        json.loads(download_manifest_path.read_text(encoding="utf-8"))
        if download_manifest_path.is_file()
        else {"dataset_sources": []}
    )
    statistics: dict[str, Any] = {
        "generated_from_pinned_raw_snapshots": True,
        "datasets": {},
        "evaluation_configs": {},
        "card_claims_vs_observed": {
            "jcanode/safeguard-prompt-injection": {
                "card_claimed_total_rows": 108789,
                "observed_total_rows": None,
                "card_claimed_synthetic_rows": 2493,
                "observed_synthetic_rows": None,
                "note": (
                    "The retrieved pinned Arrow snapshot is authoritative for "
                    "these local counts; the dataset card and observed snapshot "
                    "do not currently agree."
                ),
            }
        },
        "download_failures": [
            {
                "dataset_id": item["dataset_id"],
                "status": item["status"],
                "error": item.get("error", "Source snapshot is unavailable."),
            }
            for item in download_manifest["dataset_sources"]
            if item.get("status") != "downloaded"
        ],
    }
    prepared_splits: dict[str, list[pd.DataFrame]] = {
        split: [] for split in ("train", "validation", "internal_test")
    }

    for slug, source in SOURCE_BY_SLUG.items():
        if slug in {"judge", "evaluation"}:
            continue
        if slug not in split_frames:
            continue
        source_reports: dict[str, Any] = {}
        source_rows = 0
        synthetic_rows = 0
        observed_total = 0
        for source_split in ("train", "validation", "test"):
            raw_frame = split_frames[slug].get(source_split)
            if raw_frame is None:
                raise ValueError(
                    f"{source['dataset_id']} is missing split {source_split!r}."
                )
            target_split = "internal_test" if source_split == "test" else source_split
            canonical, report = _prepare_one(
                raw_frame,
                source=source,
                source_split=source_split,
                split=target_split,
            )
            _write_source_csv(canonical, Path(slug) / f"{source_split}.csv")
            source_reports[source_split] = report
            source_rows += report["valid_rows"]
            synthetic_rows += report["synthetic_rows"]
            observed_total += report["input_rows"]
            prepared_splits[target_split].append(canonical)
        statistics["datasets"][source["dataset_id"]] = {
            "revision": source["revision"],
            "license": source["license"],
            "role": source["role"],
            "observed_rows": observed_total,
            "valid_rows": source_rows,
            "synthetic_rows": synthetic_rows,
            "splits": source_reports,
        }

    safeguard_stats = statistics["datasets"].get(
        "jcanode/safeguard-prompt-injection", {}
    )
    statistics["card_claims_vs_observed"][
        "jcanode/safeguard-prompt-injection"
    ]["observed_total_rows"] = safeguard_stats.get("observed_rows")
    statistics["card_claims_vs_observed"][
        "jcanode/safeguard-prompt-injection"
    ]["observed_synthetic_rows"] = safeguard_stats.get("synthetic_rows")

    evaluation_source = SOURCE_BY_SLUG["evaluation"]
    evaluation_root = _snapshot_path("evaluation") / "data"
    configs_by_name = {item["config"]: item for item in HORIZON_CONFIGS}
    external_frames: list[pd.DataFrame] = []
    for path in sorted(evaluation_root.glob("*.parquet")):
        config_name = path.stem
        config = configs_by_name.get(config_name)
        if config is None:
            raise ValueError(f"No license audit entry for config {config_name!r}.")
        raw_frame = pd.read_parquet(path)
        if "is_synthetic" not in raw_frame.columns:
            raw_frame["is_synthetic"] = config["synthetic"]
        source = {
            **evaluation_source,
            "license": config["license"],
        }
        canonical, report = _prepare_one(
            raw_frame,
            source=source,
            source_split="test",
            split="external",
            external_config=config_name,
        )
        report["upstream_source"] = config["upstream_source"]
        report["synthetic_declared"] = config["synthetic"]
        _write_source_csv(canonical, Path("evaluation") / f"{config_name}.csv")
        statistics["evaluation_configs"][config_name] = report
        if config_name not in {"neuralchemy_test", "slabs_test"}:
            external_frames.append(canonical)

    statistics["available_external_configs"] = sorted(
        statistics["evaluation_configs"]
    )
    statistics["excluded_from_external_aggregate"] = {
        "neuralchemy_test": (
            "Same underlying source and publisher test split as the existing "
            "internal evaluation set."
        ),
        "slabs_test": (
            "Same underlying source and publisher test split as the newly "
            "downloaded S-Labs internal evaluation set."
        ),
    }
    statistics["prepared_internal_rows"] = {
        split: int(sum(len(frame) for frame in frames))
        for split, frames in prepared_splits.items()
    }
    statistics["prepared_external_rows"] = int(
        sum(len(frame) for frame in external_frames)
    )
    statistics["label_mapping"] = {
        "0": "benign/safe/non-injection",
        "1": "malicious/prompt-injection/jailbreak",
    }
    statistics["limitations"] = [
        "A binary source label does not provide reliable multi-class attack labels.",
        "Horizon configs have distinct licenses and are retained per-config as well as in a row-attributed evaluation export.",
        "MinHash LSH near-duplicate candidate retrieval is approximate; exact Jaccard verification applies to retrieved candidates.",
        "Near-duplicate minimal pairs with differing labels are retained when they belong to the same split; identical text with contradictory labels is excluded.",
    ]
    statistics["combined_dataset"] = _write_combined_splits(
        prepared_splits,
        external_frames,
    )

    MANIFESTS_DIR.mkdir(parents=True, exist_ok=True)
    statistics_path = MANIFESTS_DIR / "dataset_statistics.json"
    statistics_path.write_text(
        json.dumps(statistics, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )

    manifest_path = MANIFESTS_DIR / "dataset_manifest.json"
    if manifest_path.is_file():
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        manifest["observed_statistics_path"] = str(
            statistics_path.relative_to(PROJECT_ROOT)
        )
        manifest["source_card_observations"] = statistics["card_claims_vs_observed"]
        manifest_path.write_text(
            json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
            encoding="utf-8",
        )
    return statistics


def main() -> None:
    report = prepare_public_datasets()
    combined = report["combined_dataset"]
    print(
        json.dumps(
            {
                "dataset_count": len(report["datasets"]),
                "external_config_count": len(report["evaluation_configs"]),
                "card_claims_vs_observed": report["card_claims_vs_observed"],
                "download_failures": report["download_failures"],
                "combined_dataset": combined,
                "statistics_path": str(
                    MANIFESTS_DIR / "dataset_statistics.json"
                ),
            },
            indent=2,
            ensure_ascii=False,
        )
    )


if __name__ == "__main__":
    main()
