# Data flow

1. The browser sends UTF-8 prompt text to `POST /api/analyze`.
2. Flask checks the content type, JSON shape, empty input, and configured size
   limits. Submitted text is treated as data and is never executed.
3. The loaded scikit-learn pipeline applies its fitted TF-IDF vectorizer and
   binary classifier. A low model probability is marked for human review; the
   probability is explicitly not calibrated confidence.
4. The explanation service reports weighted features associated with the
   predicted class. It does not claim to prove intent.
5. SQLAlchemy stores classification, probabilities, model name, timestamp,
   and optional prompt text. Text is not retained unless `store_prompt` is
   explicitly true.
6. Statistics and history endpoints read persisted records. Injection and
   jailbreak subtotals remain unavailable because the target labels are
   binary.
7. Dataset download, cleaning, training, and evaluation run as separate CLI
   commands and write to `machine_learning/`.
