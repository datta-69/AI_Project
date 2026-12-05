"""Initialize the configured SQLite database without loading the ML model."""

from backend.app.config import Config
from backend.app.database.db import Database


def main() -> None:
    database = Database(Config.DATABASE_URL or Config.DATABASE_PATH)
    database.engine.dispose()
    print("Database schema is initialized.")


if __name__ == "__main__":
    main()
