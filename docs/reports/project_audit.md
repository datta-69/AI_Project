# PromptShield AI — Project Audit Report

**Audit date:** 2026-12-05  
**Scope:** Existing source, tests, templates, static assets, model/report
artifacts, SQLite schema, dependencies, configuration, documentation, and
deployment readiness. No files were deleted or moved.

> Historical snapshot: this report records the audit before the separately
> approved project restructuring. Its tree and file references describe the
> pre-restructure layout, not the current project structure.

## Executive summary

The existing application is a working local Flask application with real
binary ML inference, database-backed history, explanations, performance
reports, and six connected pages. The existing structure is small and
reasonably separated; replacing it with a deeper `app/`/`ml/` hierarchy would
create churn without an immediate architectural benefit.

The main security issue was unauthenticated access to shared history and
dashboard activity when the service receives remote connections. The API now
rejects non-loopback clients for history reads, deletes, and dashboard
statistics. This is a local-use boundary, not authentication or per-user data
isolation. Public/shared hosting remains unsupported.

The model is binary (safe/malicious), not three-way. Its `predict_proba`
values are explicitly uncalibrated; no abstention/needs-review threshold has
been validated. The current detector should not be treated as a security
guarantee.

## Current project structure

```text
.
├── app.py
├── config.py
├── README.md
├── AUDIT-REPORT.md
├── requirements.txt
├── requirements-dev.txt
├── src/
│   ├── __init__.py
│   ├── api.py
│   ├── dataset_audit.py
│   ├── explainability.py
│   ├── explore_dataset.py
│   ├── history_store.py
│   ├── predict.py
│   ├── train_models.py
│   └── web.py
├── tests/
│   ├── test_api.py
│   ├── test_dataset_audit.py
│   ├── test_explore_dataset.py
│   └── test_train_models.py
├── templates/
│   ├── about.html
│   ├── analyzer.html
│   ├── base.html
│   ├── dashboard.html
│   ├── history.html
│   ├── performance.html
│   └── results.html
├── static/
│   ├── css/app.css
│   ├── js/app.js
│   └── vendor/                 # locally served Bootstrap, Chart.js, licenses
├── models/                     # generated, ignored .joblib artifacts
├── reports/                    # generated, ignored JSON and charts
└── database/detections.sqlite3 # generated, ignored local database
```

`.venv/` and `__pycache__/` are local/generated and ignored. No source dataset,
notebook, `.env`, production WSGI configuration, or deployment manifest is
present. The workspace root is not a Git repository, so tracked/untracked
status and commit history could not be audited; `.gitignore` is present.

## Existing features verified

- Hugging Face NeurAlchemy `core` dataset audit, including required fields,
  missing values, duplicates, group overlap, and exact-text split overlap.
- EDA reports and three dataset visualizations.
- Real Multinomial Naive Bayes and Logistic Regression training, validation
  tuning, held-out test evaluation, and serialized TF-IDF pipelines.
- Flask pages and API for analysis, health, history, statistics, and model
  performance.
- Logistic Regression feature-contribution explanations, SQLite history,
  opt-in-only prompt retention, input size/type validation, and deletion.
- Six UI pages, local Bootstrap/Chart.js assets, responsive navigation,
  charts, tables, loading/error/empty states, and Mermaid architecture source.

The current trained model's test accuracy is 0.9501 and macro-F1 is 0.9484,
as recorded in `reports/model_performance.json` and the README. These are
existing measured results, not results from this audit.

## Findings and remediation

| Priority | Finding | Status |
|---|---|---|
| Medium | `/api/history`, history deletion, and `/api/statistics` (which includes recent activity) could expose or alter shared history from a remote client. | Fixed for direct remote clients with a loopback-only guard; test verifies remote peer denial, including a forged `X-Forwarded-For` header. |
| High | No production authentication, per-user isolation, rate limiting, or production WSGI/server configuration. | Still missing. The application is explicitly local-only; do not expose it through a public/shared host or reverse proxy. |
| Medium | `predict_proba` output is uncalibrated, and there is no validated abstention/needs-review behavior. | Limitation documented; calibration/abstention needs validation-set experiments before implementation. |
| Medium | Generic `.joblib` filenames are ignored and have no artifact manifest, version, or checksum. | Keep artifacts trusted and locally generated. Deployment packaging/version tracking remains needed. |
| Medium | History has no retention/expiry policy. | Prompt text is opt-in and the existing local database is empty, but metadata can accumulate indefinitely. |
| Low | UI used the previous product name, Sentinel AI. | Updated to PromptShield AI in the shared base template. |
| Low | Pylance reported a deprecated context-manager generator annotation. | Updated to `collections.abc.Generator`; workspace diagnostics now report no issues. |
| Low | Tests were written with `unittest`; pytest was not installed or declared. | Added `requirements-dev.txt` with pytest; existing tests are discovered by pytest. |

Security review found no additional issues in the inspected SQL parameter
handling, template escaping/DOM rendering, input validation, debug settings,
external executable script loading, file uploads, or chart filename allowlist.
The application does not execute submitted prompts. Model deserialization
through joblib remains safe only when the configured artifact is trusted.

### Security finding summary

| # | Severity | File | Lines | Vulnerability | Confidence |
|---|----------|------|-------|---------------|------------|
| 1 | 🟡 MEDIUM | `src/api.py` | 54-75, 157-222 | Unauthenticated history read/delete could expose opted-in prompts on shared deployments; non-loopback requests are now denied | 9/10 |

The guard uses the direct peer address and deliberately does not trust
forwarded headers. A reverse proxy can make remote users appear local to the
application, so this is not a substitute for authentication. Do not deploy
behind a reverse proxy until per-user authorization and isolation are
implemented.

## ML, database, and API audit

- **Dataset and labels:** README identifies the public dataset and Apache-2.0
  dataset-card license. The saved audit reports 6,274 rows with no required
  blanks, within-split exact duplicates, or cross-split group/text overlap.
  The target is binary; `jailbreak` is a category among malicious records, not
  an independent label. Kaggle sources were not separately evaluated.
- **Training and inference:** Both classifiers use the shared scikit-learn
  TF-IDF pipeline. Hyperparameter selection uses training CV and validation
  metrics; test is reserved for final evaluation. Flask loads an existing
  serialized model at application creation and does not train on startup.
- **Reliability:** Class-wise metrics and confusion matrices are present.
  Class imbalance is reported. Multilingual performance is not established.
  Ambiguous/low-margin inputs are not currently marked uncertain.
- **SQLite:** The only table is `detections`; it has a classification check,
  confidence bounds, and a creation-time index. Parameterized values protect
  query inputs; dynamic SQL fragments are limited to fixed clauses. The
  read-only audit found integrity `ok`, zero records, and zero retained prompt
  texts. No schema migration or database deletion was performed.
- **API and UI:** API payloads are validated and bounded. Jinja autoescaping
  and frontend `textContent`/DOM construction avoid interpreting prompt text
  as HTML. Regression tests exercise markup/Unicode input and SQL-like search
  payloads. Static performance charts are restricted to an allowlist.
  Frontend calls match the existing API routes.
- **Dependencies:** Pylance resolved all project imports. Runtime
  `requirements.txt` includes Flask and the data/training stack; `pytest` is
  now isolated in `requirements-dev.txt`. No package was identified as
  unequivocally unused because training/EDA imports justify the scientific
  packages.

## Files to keep, update, and remove

### Keep

- All `src/` modules: each supports dataset inspection, training, inference,
  explanations, API routing, web pages, or history persistence.
- All seven templates and the single CSS/JS frontend implementation: each page
  is routed and tested; the common shell is shared through `base.html`.
- Bootstrap and Chart.js vendor assets and their license files: the UI uses
  responsive table utilities and charts, and assets are served locally.
- Existing model/report artifacts and the SQLite database: they are generated
  local state, not source-controlled inputs. Keep their `.gitignore` rules.

### Updated in this audit

- `src/api.py`: loopback-only protection for history and dashboard activity.
- `src/history_store.py`: corrected generator annotation.
- `templates/base.html`: PromptShield AI product name.
- `tests/test_api.py`: remote-access regression test and updated branding test.
- `requirements-dev.txt`: pytest test-runner dependency.
- `README.md`: audit link, product name, security boundary, and verified test
  outcomes.

### Remove

**No source files or features are recommended for deletion.** No duplicate
implementation, unreferenced route/page, or unused static asset was confirmed.
Do not delete `.venv/`, local model artifacts, reports, or the database as
cleanup: they are ignored generated state, and deleting them can remove the
working environment, trained artifacts, or user data.

## Missing functionality and recommended next work

1. Before any public deployment, add actual authentication and per-user history
   authorization/isolation, CSRF protections for authenticated state-changing
   requests, rate limiting, and a production WSGI configuration.
2. Add `.env.example` and deployment instructions; define how trusted model
   artifacts are built, versioned, checksummed, and made available at runtime.
3. Add a safe migration/backup procedure before any database schema change,
   plus a documented history retention policy.
4. Evaluate probability calibration and an abstention threshold using
   validation data, then report test performance without tuning on test.
5. Add automated browser/end-to-end and responsive tests. Current browser
   checks were manual, not a persistent test suite.
6. Document multilingual limitations and evaluate additional language data
   before claiming multilingual support.
7. Keep binary output until a validated three-class dataset or defensible,
   separately evaluated taxonomy is available.
8. Consider separating production runtime dependencies from offline
   dataset/EDA/training dependencies once the hosting target is selected.

No file was deleted, moved, database-migrated, or model-retrained as part of
this audit.

## Verification run for this audit

- `.venv/bin/python -m pytest -q`: **23 passed, 17 subtests passed**.
- `node --check static/js/app.js`: passed.
- `.venv/bin/python -m py_compile app.py config.py src/*.py tests/*.py`: passed.
- Pylance workspace diagnostics: no diagnostics after the annotation fix.
- Real saved-model smoke test: safe and malicious examples returned normalized
  probabilities; a remote history request returned HTTP 403.
- SQLite opened read-only; integrity check returned `ok`.
