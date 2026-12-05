# Dataset sources

## NeurAlchemy Prompt Injection Dataset

- Source: <https://huggingface.co/datasets/neuralchemy/Prompt-injection-dataset>
- Configuration: `core`
- License declared by the dataset card: Apache-2.0
- Download date for the committed local CSV export: 2026-12-05
- Splits: train (4,391), validation (941), test (942)
- Native target: `0=benign`, `1=malicious`
- Fields preserved: text, label, category, source, severity, group ID,
  augmentation flag, tags, and publisher-provided split

The source contains categories including jailbreak and injection-related
examples but does not define a validated three-class target. This project
does not infer jailbreak or injection labels from category names.

Download and prepare reproducibly:

```bash
python -m scripts.download_dataset
python -m scripts.prepare_dataset
```

The raw export is `machine_learning/datasets/raw/prompt_injection.csv`; the
cleaned, split-preserving file is
`machine_learning/datasets/processed/cleaned_prompts.csv`. The preparation
report records removed invalid/duplicate rows and cross-split overlap checks.
The source card and terms should be rechecked before redistribution.
