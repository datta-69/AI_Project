# Model documentation

The active production artifact is a sigmoid-calibrated Linear SVM with
combined word and character TF-IDF features. Candidate Naive Bayes, Logistic
Regression, Linear SVM, and Random Forest models are evaluated during offline
training, but only the selected calibrated model is serialized for serving.
Its model identity, SHA-256 digest, validation threshold, and evaluation key
are recorded in `machine_learning/model_registry/production_model.json`.

The output class is binary (`safe` or `malicious`). Calibration uses validation
data only; the reported probability is not proof of intent or a security
guarantee. Feature contributions describe learned associations and do not
establish intent. Joblib deserialization can execute code; only load artifacts
produced by a trusted training run.

The `/api/analyze` route screens prompts in-process; it does not call or
forward content to an LLM provider. See `machine_learning/README.md` for the
training workflow. Current internal and external metrics are reported in
`machine_learning/evaluation_results/metrics/model_performance.json`.
