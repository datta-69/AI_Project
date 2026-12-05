# Evaluation results

All metrics and charts are generated from the pinned public datasets and trained
pipelines. `metrics/` contains JSON and CSV reports, `charts/` contains model
comparisons, ROC/PR, latency, tuning and EDA plots, `confusion_matrices/`
contains held-out test matrices, `robustness/` contains controlled perturbation
evaluations, and `reports/` contains dataset quality and preparation summaries.

Regenerate with `python -m scripts.prepare_datasets`,
`python -m machine_learning.src.explore_dataset`,
`python -m machine_learning.src.train_classical`, and
`python -m machine_learning.src.evaluate_robustness`. Transformer training is
an optional explicit command documented in `machine_learning/README.md`.
