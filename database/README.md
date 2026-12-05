# Database

The application uses SQLite through the backend repository layer. The active
database is `backend/instance/detections.sqlite3`; it is excluded from version
control and is not duplicated here.

`backend/app/database/db.py` manages schema initialization and idempotent
versioned migrations via the `schema_migrations` table. Prompt text is stored
only when a caller explicitly opts in.
