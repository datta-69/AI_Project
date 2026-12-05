"""Download pinned public dataset snapshots and record their provenance."""

from __future__ import annotations

import csv
import hashlib
import json
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from huggingface_hub import HfApi, snapshot_download
from huggingface_hub.errors import HfHubHTTPError

from machine_learning.configs import PROJECT_ROOT
from machine_learning.configs.dataset_sources import DATASET_SOURCES, HORIZON_CONFIGS

RAW_ROOT = PROJECT_ROOT / "machine_learning/datasets/raw"
MANIFEST_ROOT = PROJECT_ROOT / "machine_learning/datasets/manifests"
MANIFEST_PATH = MANIFEST_ROOT / "dataset_manifest.json"
SOURCES_PATH = MANIFEST_ROOT / "dataset_sources.csv"
LICENSES_PATH = MANIFEST_ROOT / "license_audit.csv"


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _snapshot_files(snapshot: Path) -> list[dict[str, Any]]:
    files = []
    for path in sorted(snapshot.rglob("*")):
        if not path.is_file() or ".cache" in path.parts:
            continue
        files.append(
            {
                "path": str(path.relative_to(PROJECT_ROOT)),
                "bytes": path.stat().st_size,
                "sha256": _sha256(path),
            }
        )
    return files


def download_public_datasets() -> dict[str, Any]:
    """Download the requested revisions without transforming source files."""
    RAW_ROOT.mkdir(parents=True, exist_ok=True)
    MANIFEST_ROOT.mkdir(parents=True, exist_ok=True)
    api = HfApi()
    retrieved_at = datetime.now(UTC).isoformat()
    entries: list[dict[str, Any]] = []

    for source in DATASET_SOURCES:
        target = RAW_ROOT / source["slug"] / source["revision"]
        entry: dict[str, Any] = {
            "dataset_id": source["dataset_id"],
            "revision": source["revision"],
            "license_declared": source["license"],
            "access": source["access"],
            "intended_role": source["role"],
            "notes": source["notes"],
            "retrieved_at_utc": retrieved_at,
            "status": "pending",
        }
        try:
            info = api.dataset_info(
                source["dataset_id"],
                revision=source["revision"],
                files_metadata=True,
            )
            snapshot = Path(
                snapshot_download(
                    repo_id=source["dataset_id"],
                    repo_type="dataset",
                    revision=source["revision"],
                    local_dir=target,
                    allow_patterns=source["files"],
                )
            )
        except HfHubHTTPError as exc:
            entry["status"] = "unavailable"
            entry["error"] = (
                "Hugging Face access/download failed "
                f"({type(exc).__name__}); check access approval and retry with "
                "'python -m scripts.download_datasets'."
            )
            entries.append(entry)
            print(f"Unavailable: {source['dataset_id']} ({type(exc).__name__})")
            continue

        files = _snapshot_files(snapshot)
        if not files:
            raise RuntimeError(
                f"No source files were downloaded for {source['dataset_id']}."
            )
        card_data = info.card_data.to_dict() if info.card_data else {}
        entry.update(
            {
                "status": "downloaded",
                "resolved_revision": info.sha,
                "card_license": card_data.get("license"),
                "snapshot_path": str(snapshot.relative_to(PROJECT_ROOT)),
                "files": files,
                "file_count": len(files),
                "total_bytes": sum(file["bytes"] for file in files),
            }
        )
        entries.append(entry)
        print(
            f"Downloaded {source['dataset_id']}: "
            f"{len(files)} files, {entry['total_bytes']} bytes"
        )

    manifest = {
        "manifest_version": 1,
        "generated_at_utc": retrieved_at,
        "reproducible_download_command": "python -m scripts.download_datasets",
        "dataset_sources": entries,
        "existing_neuralchemy_csv_export": {
            "path": "machine_learning/datasets/raw/prompt_injection.csv",
            "description": (
                "Existing CSV export; includes publisher splits and is not a "
                "byte-preserved native source file."
            ),
        },
    }
    MANIFEST_PATH.write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    _write_csv(
        SOURCES_PATH,
        (
            {
                "dataset_id": source["dataset_id"],
                "revision": source["revision"],
                "license_declared": source["license"],
                "access": source["access"],
                "intended_role": source["role"],
                "notes": source["notes"],
                "status": next(
                    item["status"]
                    for item in entries
                    if item["dataset_id"] == source["dataset_id"]
                ),
            }
            for source in DATASET_SOURCES
        ),
    )
    _write_csv(
        LICENSES_PATH,
        [
            {
                "dataset_id": source["dataset_id"],
                "config": "",
                "license_declared": source["license"],
                "upstream_source": source["dataset_id"],
                "access": source["access"],
                "training_use": (
                    "not approved; evaluation only"
                    if source["role"] == "external_evaluation_only"
                    else "candidate; verify upstream terms and row provenance"
                ),
                "redistribution": "verify upstream license and source-level terms",
                "notes": source["notes"],
            }
            for source in DATASET_SOURCES
        ]
        + [
            {
                "dataset_id": "Horizon-Labs/prompt-injection-eval-suite",
                "config": config["config"],
                "license_declared": config["license"],
                "upstream_source": config["upstream_source"],
                "access": "public",
                "training_use": "not approved; external evaluation only",
                "redistribution": (
                    "retain source attribution and comply with the config license"
                ),
                "notes": (
                    "Synthetic rows"
                    if config["synthetic"]
                    else "Upstream benchmark rows"
                ),
            }
            for config in HORIZON_CONFIGS
        ],
    )
    return manifest


def _write_csv(path: Path, rows) -> None:
    rows = list(rows)
    with path.open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def main() -> None:
    manifest = download_public_datasets()
    for entry in manifest["dataset_sources"]:
        print(f"{entry['status']}: {entry['dataset_id']}")
        if entry.get("error"):
            print(f"  {entry['error']}")
    print(f"Manifest: {MANIFEST_PATH}")


if __name__ == "__main__":
    main()
