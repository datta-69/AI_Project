# PromptShield AI machine learning

The ML pipeline collects pinned public datasets, preserves original snapshots,
creates source-aware deduplicated splits, trains classical models offline, and
evaluates them on an internal holdout and a separate external suite. The Flask
app only loads saved model artifacts; it never downloads data or trains during
startup.

## Dataset acquisition and preparation

From the project root:

```bash
python -m scripts.download_datasets
python -m scripts.prepare_datasets
python -m machine_learning.src.dataset_audit
python -m machine_learning.src.explore_dataset
```

Pinned revisions, raw file hashes, dataset-card declarations, per-configuration
licenses, access failures, and citations are stored under
`datasets/manifests/`. Original files are under `datasets/raw/`; source exports
and cleaned CSVs are under `datasets/processed/`; the approved training,
validation, internal test, and external test CSVs are under `datasets/combined/`.
Preparation is reproducible and never overwrites raw source snapshots.
Dataset payloads are intentionally excluded from the public Git repository;
download them locally only after reviewing the upstream redistribution terms.
The small active classical model and its matching registry metadata are included
for running the screening app without the training data.

The pinned snapshots contain 6,274 Neuralchemy rows (Apache-2.0), 15,291
S-Labs rows (MIT), 116,417 observed SafeGuard rows (Apache-2.0), and 16
Horizon evaluation configurations. Hlyn's Judge dataset is gated and was not
downloaded; no access restriction was bypassed. SafeGuard's observed snapshot
does not match the dataset card's stated total or synthetic count; the
statistics report records both values and treats the pinned files as the
source for local counts.

The combined files currently contain 119,902 training rows, 8,717 validation
rows, 8,843 internal test rows, and 21,574 external evaluation rows. Exact
normalized conflicting labels are excluded. Near-duplicate candidates are
verified with exact Jaccard similarity over token shingles and kept in a
single split. MinHash LSH candidate discovery is approximate, so the manifest
documents that near-duplicate retrieval may miss candidates. External data is
never used for training or model selection. The Horizon suite has mixed
per-configuration licenses; retain source attribution and follow each license.

The final target remains binary (`0=safe`, `1=malicious`). Dataset source
labels do not support a consistent ground-truth distinction between prompt
injection and jailbreak, so the project does not fabricate those subtypes.
The external suite includes single-class configs; those are reported as
hard-negative false-positive or positive-recall evaluations, not as full
binary metrics.

## Classical training and evaluation

Install the project's standard requirements, then run:

```bash
python -m machine_learning.src.train_classical
python -m machine_learning.src.evaluate_robustness
```

The trainer compares Multinomial Naive Bayes, Logistic Regression, and Linear
SVM with word, character, and combined TF-IDF features. A Random Forest
baseline is included with a stratified training-row cap for resource control.
Selection uses validation PR-AUC and class-wise metrics; hyperparameter
selection uses group-aware cross-validation on training data. Sigmoid
calibration and the operational threshold use validation data only. The
internal test and external suite are evaluation-only. Threshold selection
maximizes validation macro-F1 subject to a false-positive-rate target of 2%;
when no candidate meets that constraint, the report marks the target unmet and
records the unconstrained fallback. This constraint describes validation data
only and does not guarantee a production or external false-positive rate.
The currently saved threshold was selected before this constraint was added;
its recorded validation FPR is 1.31% and internal test FPR is 1.07%, while its
external evaluation FPR is 18.09%. Re-training will apply the constrained
selection and generate a new report; external generalization remains a known
limitation.

Only the selected calibrated production model is serialized to
`saved_models/best_model.joblib`; its identity and SHA-256 digest are recorded
in `model_registry/production_model.json`. Other candidate models are
evaluated in memory, and their comparison metrics remain in the JSON/CSV
reports without leaving additional model binaries or registry sidecars.
Experiment records are appended to `experiment_tracking/experiments.jsonl`.
JSON/CSV metrics, source-wise results, confusion matrices, latency, ROC/PR
curves, and charts are written under `evaluation_results/`. The Flask loader
checks the registered digest before deserializing the production artifact.
Only use artifacts produced by a trusted training run; joblib is not a safe
format for untrusted files.
External language-wise results are also emitted to
`evaluation_results/metrics/language_wise_metrics.csv`; source-provided
language tags and sparse group sizes make these diagnostic, not language
certification.

## Optional transformer experiment

Transformer dependencies are separate from basic app requirements:

```bash
python -m pip install -r requirements-transformer.txt
python -m machine_learning.src.train_transformer --pilot
```

The completed capped pilot used 1,500 training, 600 validation, 600 internal
test, and 1,000 external examples on CPU for 50 steps (11.7 seconds). A
validation-only threshold of 0.23 produced internal macro-F1 0.825 and PR-AUC
0.837; on the sampled external set, macro-F1 was 0.626, PR-AUC 0.741, and
false-positive rate 0.656. The pilot is deliberately undertrained and was not
promoted. It demonstrates that the training path runs, not that the transformer
generalizes well. Its local artifact and full metrics are under
`saved_models/transformer_pilot/` and
`evaluation_results/metrics/transformer_pilot.json`.

The full run was not performed: this environment has no CUDA or MPS GPU, and
the pilot metrics do not justify a costly CPU run or production promotion.
When suitable compute and validation evidence are available, the full run is:

```bash
python -m machine_learning.src.train_transformer
```

DistilBERT is pinned to a verified Apache-2.0 revision and requires local
checkpoint access. DeBERTa-v3-base is declared as MIT but its inspected
revision did not provide a safetensors checkpoint; safe loading is required,
so it must not be trained or loaded from an unsafe weight file. The code only
loads weights through `use_safetensors=True`. Device selection (CUDA, MPS, or
CPU), actual training duration, checkpoint revision, hyperparameters, and
validation/test metrics are recorded. The transformer is optional and is never
required for standard application startup.

## Production and API integration

The API uses the saved calibrated Linear SVM by default. To point the backend
at a different trusted artifact, configure `MODEL_PATH` and, when available,
`MODEL_METADATA_PATH`. The response identifies the model and version, returns
class probabilities, and marks uncertain or rule/model conflict cases for
review. Deterministic rules are advisory and cannot overwrite the model
verdict. The local `/api/analyze` endpoint treats prompts as data, screens them
in-process, and does not forward them to a provider. The `/v1/*` gateway is a
separate path: it forwards ALLOW requests to the configured upstream provider
and never forwards BLOCK requests in `ENFORCE` mode. Optional `SHADOW` mode
forwards inbound prompts that would be blocked or reviewed and records
`WOULD_BLOCK` / `WOULD_REVIEW`; authentication, validation, output checks, and
tool-action checks remain enforced. The detection pipeline applies fast
advisory heuristics before the pluggable classifier. Prompt history for local
analysis is opt-in; gateway audit records exclude prompt and response content.

Run the focused tests from the project root:

```bash
python -m pytest tests/unit/test_dataset_validator.py \
  tests/unit/test_train_classical.py tests/unit/test_hybrid_detector.py \
  tests/unit/test_prediction.py tests/unit/test_model_service.py \
  tests/integration/test_api.py
```

Metrics describe only the datasets and splits named in the generated report.
They are not a guarantee of resistance to novel, multilingual, obfuscated, or
indirect prompt injection attacks.

The seven notebooks under `notebooks/` are thin entry points to the shared
scripts and services; they intentionally do not maintain a second copy of the
preprocessing or training logic.
