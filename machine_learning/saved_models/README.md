# Saved models

The repository includes `best_model.joblib`, the selected sigmoid-calibrated
production model, so a clone can run the screening app. Its metadata and
SHA-256 digest are stored in `machine_learning/model_registry/production_model.json`;
candidate models are compared in memory and their metrics remain in the
evaluation reports.

Transformer training is optional and saves local safetensors artifacts under a
model-specific subdirectory; application startup never downloads a model.

To regenerate the classical model, run
`python -m machine_learning.src.train_classical` after dataset preparation.
Transformer binaries and training data are not included. Do not load artifacts
from untrusted sources; joblib files are executable deserialization inputs, and
transformer artifacts must remain local and match their checksum manifest.
