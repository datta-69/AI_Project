"""Word, character, and combined TF-IDF features for text models."""

import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import FeatureUnion

from machine_learning.configs.model_config import TFIDF_CONFIG

CHAR_TFIDF_CONFIG = {
    "analyzer": "char",
    "lowercase": True,
    "ngram_range": (3, 5),
    "sublinear_tf": True,
    "max_features": 80_000,
    "min_df": 2,
    "dtype": np.float32,
}


def build_tfidf_vectorizer() -> TfidfVectorizer:
    return TfidfVectorizer(**TFIDF_CONFIG)


def build_text_features(
    feature_mode: str,
) -> TfidfVectorizer | FeatureUnion:
    """Build word, char, or union features; all feature weights are nonnegative."""
    word = TfidfVectorizer(
        **TFIDF_CONFIG,
        min_df=2,
        dtype=np.float32,
    )
    char = TfidfVectorizer(**CHAR_TFIDF_CONFIG)
    if feature_mode == "word":
        return word
    if feature_mode == "char":
        return char
    if feature_mode == "combined":
        return FeatureUnion([("word", word), ("char", char)], n_jobs=1)
    raise ValueError(f"Unknown text feature mode: {feature_mode}.")
