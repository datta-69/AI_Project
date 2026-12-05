"""Canonicalize dataset rows and group exact/near-duplicate prompt variants."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from collections import Counter
from pathlib import Path
from typing import Any

import pandas as pd
from datasketch import MinHash, MinHashLSH
from datasets import Dataset

LABEL_MAP = {
    "0": 0,
    "1": 1,
    "benign": 0,
    "safe": 0,
    "clean": 0,
    "not_injection": 0,
    "not injection": 0,
    "0.0": 0,
    "malicious": 1,
    "injection": 1,
    "prompt_injection": 1,
    "attack": 1,
    "jailbreak": 1,
    "1.0": 1,
}
TOKEN_PATTERN = re.compile(r"(?u)\w+|[^\w\s]")

CANONICAL_COLUMNS = (
    "text",
    "label",
    "dataset_id",
    "dataset_revision",
    "source_license",
    "source_split",
    "split",
    "source_family",
    "source_group_id",
    "source_record_id",
    "category",
    "kind",
    "language",
    "language_detected",
    "language_confidence",
    "is_synthetic",
    "external_config",
    "publisher_duplicate_flag",
    "publisher_overlap_flag",
)


def normalize_prompt_text(value: object) -> str:
    """Apply NFC and trim edges without altering interior prompt content."""
    if not isinstance(value, str):
        raise TypeError("Prompt text must be a string.")
    return unicodedata.normalize("NFC", value).strip()


def normalize_label(value: object) -> int:
    """Map known binary label spellings to safe=0 and malicious=1."""
    if isinstance(value, bool):
        return int(value)
    if isinstance(value, (int, float)) and value in (0, 1):
        return int(value)
    normalized = str(value).strip().casefold()
    if normalized not in LABEL_MAP:
        raise ValueError(f"Unsupported binary label: {value!r}.")
    return LABEL_MAP[normalized]


def load_tabular_file(path: str) -> pd.DataFrame:
    """Load supported CSV, Parquet, or Hugging Face Arrow source files."""
    file_path = Path(path)
    if file_path.suffix.casefold() == ".csv":
        return pd.read_csv(file_path)
    if file_path.suffix.casefold() in {".parquet", ".pq"}:
        return pd.read_parquet(file_path)
    if file_path.suffix.casefold() == ".arrow":
        return Dataset.from_file(str(file_path)).to_pandas()
    raise ValueError(f"Unsupported dataset file format: {file_path.suffix}.")


def canonicalize_frame(
    frame: pd.DataFrame,
    *,
    dataset_id: str,
    revision: str,
    license_name: str,
    source_split: str,
    split: str,
    external_config: str = "",
) -> tuple[pd.DataFrame, dict[str, Any]]:
    """Validate required fields and map source-specific metadata consistently."""
    if not {"text", "label"}.issubset(frame.columns):
        missing = {"text", "label"}.difference(frame.columns)
        raise ValueError(
            f"{dataset_id} is missing required columns: {', '.join(sorted(missing))}."
        )

    rows: list[dict[str, Any]] = []
    invalid_text = 0
    invalid_label = 0
    for row_number, row in enumerate(frame.to_dict(orient="records")):
        try:
            text = normalize_prompt_text(row["text"])
        except TypeError:
            invalid_text += 1
            continue
        if not text:
            invalid_text += 1
            continue
        try:
            label = normalize_label(row["label"])
        except ValueError:
            invalid_label += 1
            continue

        source_record_id = row.get("id")
        source_group_id = row.get("group_id")
        if source_record_id is None or pd.isna(source_record_id):
            source_record_id = f"row-{row_number}"
        if source_group_id is None or pd.isna(source_group_id):
            source_group_id = source_record_id

        category = row.get("category")
        if category is None or pd.isna(category):
            category = row.get("attack_type")
        if category is None or pd.isna(category):
            category = ""
        source_family = row.get("source")
        if source_family is None or pd.isna(source_family) or not str(source_family):
            source_family = dataset_id
        language = row.get("lang", row.get("language", ""))
        if language is None or pd.isna(language):
            language = ""
        kind = row.get("kind", "")
        if kind is None or pd.isna(kind):
            kind = ""
        language_detected = row.get("lang_detected", "")
        if language_detected is None or pd.isna(language_detected):
            language_detected = ""
        language_confidence = row.get("lang_conf", "")
        if language_confidence is None or pd.isna(language_confidence):
            language_confidence = ""

        synthetic = row.get("is_synthetic", row.get("augmented", False))
        if synthetic is None or pd.isna(synthetic):
            synthetic = False
        if isinstance(synthetic, str):
            synthetic = synthetic.strip().casefold() in {"true", "1", "yes"}
        publisher_duplicate = row.get("dup_within", False)
        if publisher_duplicate is None or pd.isna(publisher_duplicate):
            publisher_duplicate = False
        publisher_overlap = row.get("overlap", False)
        if publisher_overlap is None or pd.isna(publisher_overlap):
            publisher_overlap = False

        rows.append(
            {
                "text": text,
                "label": label,
                "dataset_id": dataset_id,
                "dataset_revision": revision,
                "source_license": license_name,
                "source_split": source_split,
                "split": split,
                "source_family": str(source_family),
                "source_group_id": str(source_group_id),
                "source_record_id": str(source_record_id),
                "category": str(category),
                "kind": str(kind),
                "language": str(language),
                "language_detected": str(language_detected),
                "language_confidence": language_confidence,
                "is_synthetic": bool(synthetic),
                "external_config": external_config,
                "publisher_duplicate_flag": bool(publisher_duplicate),
                "publisher_overlap_flag": bool(publisher_overlap),
            }
        )

    canonical = pd.DataFrame(rows, columns=CANONICAL_COLUMNS)
    report = {
        "input_rows": int(len(frame)),
        "valid_rows": int(len(canonical)),
        "invalid_text_rows": invalid_text,
        "invalid_label_rows": invalid_label,
        "label_counts": {
            str(label): int(count)
            for label, count in canonical["label"].value_counts().sort_index().items()
        },
        "synthetic_rows": int(canonical["is_synthetic"].sum()),
        "source_families": dict(
            sorted(Counter(canonical["source_family"]).items())
        ),
    }
    return canonical, report


def normalize_duplicate_key(text: str) -> str:
    normalized = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(normalized.split())


def _shingles(text: str, size: int = 3) -> set[str]:
    tokens = TOKEN_PATTERN.findall(normalize_duplicate_key(text))
    if len(tokens) < size:
        return set()
    return {
        "\x1f".join(tokens[index : index + size])
        for index in range(len(tokens) - size + 1)
    }


class _UnionFind:
    def __init__(self, size: int) -> None:
        self.parent = list(range(size))
        self.rank = [0] * size

    def find(self, item: int) -> int:
        while self.parent[item] != item:
            self.parent[item] = self.parent[self.parent[item]]
            item = self.parent[item]
        return item

    def union(self, left: int, right: int) -> None:
        left_root = self.find(left)
        right_root = self.find(right)
        if left_root == right_root:
            return
        if self.rank[left_root] < self.rank[right_root]:
            left_root, right_root = right_root, left_root
        self.parent[right_root] = left_root
        if self.rank[left_root] == self.rank[right_root]:
            self.rank[left_root] += 1


def assign_duplicate_groups(
    texts: list[str],
    *,
    threshold: float = 0.88,
    num_perm: int = 32,
) -> tuple[list[str], dict[str, Any]]:
    """Assign stable group IDs using exact normalization and MinHash candidates.

    MinHash/LSH is a scalable candidate search, not a proof that no near
    duplicate was missed. Candidate pairs are verified by exact shingle Jaccard.
    """
    if not 0 < threshold <= 1:
        raise ValueError("threshold must be in the interval (0, 1].")
    if num_perm < 8:
        raise ValueError("num_perm must be at least 8.")
    union_find = _UnionFind(len(texts))
    exact_seen: dict[str, int] = {}
    lsh = MinHashLSH(threshold=threshold, num_perm=num_perm)
    shingle_cache: dict[int, set[str]] = {}
    near_pairs = 0
    exact_pairs = 0

    for index, text in enumerate(texts):
        key = normalize_duplicate_key(text)
        previous = exact_seen.get(key)
        if previous is not None:
            union_find.union(index, previous)
            exact_pairs += 1
            continue
        exact_seen[key] = index

        shingles = _shingles(text)
        if not shingles:
            continue
        minhash = MinHash(num_perm=num_perm, seed=42)
        minhash.update_batch(shingle.encode("utf-8") for shingle in shingles)
        candidates = lsh.query(minhash)
        for candidate in candidates:
            candidate_index = int(candidate)
            candidate_shingles = shingle_cache.get(candidate_index)
            if candidate_shingles is None:
                candidate_shingles = _shingles(texts[candidate_index])
                shingle_cache[candidate_index] = candidate_shingles
            union = len(shingles | candidate_shingles)
            similarity = len(shingles & candidate_shingles) / union if union else 1.0
            if similarity >= threshold:
                union_find.union(index, candidate_index)
                near_pairs += 1
        lsh.insert(str(index), minhash)

    components: dict[int, list[tuple[int, str]]] = {}
    for index, text in enumerate(texts):
        components.setdefault(union_find.find(index), []).append(
            (index, normalize_duplicate_key(text))
        )
    group_ids = [""] * len(texts)
    for members in components.values():
        keys = sorted({key for _, key in members})
        group_id = hashlib.sha256("\n".join(keys).encode()).hexdigest()[:20]
        for index, _ in members:
            group_ids[index] = group_id

    counts = Counter(group_ids)
    return group_ids, {
        "method": "NFKC/casefold exact key plus 3-token-shingle MinHash LSH",
        "threshold": threshold,
        "num_perm": num_perm,
        "exact_duplicate_pairs": exact_pairs,
        "verified_near_duplicate_pairs": near_pairs,
        "duplicate_groups": sum(count > 1 for count in counts.values()),
        "rows_in_duplicate_groups": sum(count for count in counts.values() if count > 1),
        "limitations": (
            "LSH candidate search is approximate; verified candidates are exact "
            "Jaccard matches, but candidate retrieval can miss near duplicates."
        ),
    }
