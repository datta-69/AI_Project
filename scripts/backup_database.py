"""Create a consistent, private SQLite backup using SQLite's online API."""

from __future__ import annotations

import sqlite3
from datetime import datetime
from pathlib import Path

from sqlalchemy.engine import make_url

from backend.app.config import Config
from machine_learning.configs import PROJECT_ROOT


def _sqlite_source_path() -> Path:
    configured_url = Config.DATABASE_URL
    if configured_url:
        url = make_url(configured_url)
        if not url.drivername.startswith("sqlite"):
            raise ValueError("Database backup supports SQLite URLs only.")
        if url.database in (None, "", ":memory:"):
            raise ValueError("A file-backed SQLite database is required for backup.")
        source = Path(url.database)
        if not source.is_absolute():
            source = PROJECT_ROOT / source
        return source
    return Path(Config.DATABASE_PATH)


def backup_database(output_path: Path | None = None) -> Path:
    source_path = _sqlite_source_path()
    if not source_path.is_file():
        raise FileNotFoundError(f"Database file not found at {source_path}.")
    if output_path is None:
        timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
        output_path = PROJECT_ROOT / "database/backups" / f"detections-{timestamp}.sqlite3"
    output_path.parent.mkdir(parents=True, exist_ok=True)

    with sqlite3.connect(source_path) as source, sqlite3.connect(output_path) as target:
        source.backup(target)
    return output_path


def main() -> None:
    print(f"SQLite backup created at {backup_database()}")


if __name__ == "__main__":
    main()
