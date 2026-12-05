"""Configuration for datasets and model training."""

from pathlib import Path

PROJECT_ROOT = Path(__file__).resolve().parents[2]
ML_ROOT = PROJECT_ROOT / "machine_learning"
DATASETS_DIR = ML_ROOT / "datasets"
RAW_DATA_DIR = DATASETS_DIR / "raw"
PROCESSED_DATA_DIR = DATASETS_DIR / "processed"
EXTERNAL_DATA_DIR = DATASETS_DIR / "external"
COMBINED_DATA_DIR = DATASETS_DIR / "combined"
MANIFESTS_DIR = DATASETS_DIR / "manifests"
RAW_DATASET_PATH = RAW_DATA_DIR / "prompt_injection.csv"
PROCESSED_DATASET_PATH = PROCESSED_DATA_DIR / "cleaned_prompts.csv"
SAVED_MODELS_DIR = ML_ROOT / "saved_models"
EVALUATION_DIR = ML_ROOT / "evaluation_results"
METRICS_DIR = EVALUATION_DIR / "metrics"
CHARTS_DIR = EVALUATION_DIR / "charts"
CONFUSION_MATRICES_DIR = EVALUATION_DIR / "confusion_matrices"
REPORTS_DIR = EVALUATION_DIR / "reports"
ROBUSTNESS_DIR = EVALUATION_DIR / "robustness"
