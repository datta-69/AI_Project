"""Shared model, feature, and tuning configuration."""

LABELS = (0, 1)
LABEL_NAMES = ("Safe", "Malicious")
LOW_CONFIDENCE_THRESHOLD = 0.60
LOW_RISK_THRESHOLD = 0.25
HIGH_RISK_THRESHOLD = 0.75
STAGE2_TIMEOUT_MS = 150.0
MAX_VALIDATION_FALSE_POSITIVE_RATE = 0.02

TFIDF_CONFIG = {
    "lowercase": True,
    "token_pattern": r"(?u)\b\w+\b",
    "ngram_range": (1, 2),
    "sublinear_tf": True,
    "max_features": 50_000,
}

BASELINE_CONFIGS = {
    "multinomial_nb": {"classifier__alpha": 1.0},
    "logistic_regression": {
        "classifier__C": 1.0,
        "classifier__max_iter": 1000,
    },
}

TUNING_GRIDS = {
    "multinomial_nb": {
        "classifier__alpha": [0.1, 0.5, 1.0, 2.0],
        "classifier__fit_prior": [True, False],
    },
    "logistic_regression": {
        "classifier__C": [0.1, 1.0, 10.0],
        "classifier__max_iter": [500, 1000],
    },
}
