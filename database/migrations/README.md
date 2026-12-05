# Database migrations

Schema upgrades are managed in `backend/app/database/db.py` using the
`schema_migrations` version table (`MIGRATIONS`). Each migration runs
idempotently inside a transaction and records its applied version and UTC
timestamp. Make a verified backup with `python -m scripts.backup_database`
before altering production data.
