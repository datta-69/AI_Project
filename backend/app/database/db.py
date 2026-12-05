"""SQLite connection management and versioned schema migrations."""

from __future__ import annotations

from collections.abc import Callable, Generator
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path

from sqlalchemy import URL, create_engine, inspect, select
from sqlalchemy.engine import Connection, Engine
from sqlalchemy.orm import Session, sessionmaker
from sqlalchemy.pool import StaticPool

from backend.app.database.models import Base, SchemaMigration


def _migration_001_initial_schema(engine: Engine, _conn: Connection) -> None:
    Base.metadata.create_all(engine)


def _migration_002_detections_metadata(engine: Engine, conn: Connection) -> None:
    if engine.dialect.name != "sqlite":
        return
    table_names = set(inspect(conn).get_table_names())
    if "detections" not in table_names:
        return
    existing_columns = {
        column["name"] for column in inspect(conn).get_columns("detections")
    }
    additions = {
        "model_version": "TEXT NOT NULL DEFAULT 'legacy'",
        "model_backend": "TEXT NOT NULL DEFAULT 'classical'",
        "needs_review": "BOOLEAN NOT NULL DEFAULT 0",
    }
    for column, declaration in additions.items():
        if column not in existing_columns:
            conn.exec_driver_sql(
                f"ALTER TABLE detections ADD COLUMN {column} {declaration}"
            )


MIGRATIONS: tuple[tuple[int, str, Callable[[Engine, Connection], None]], ...] = (
    (1, "001_initial_schema", _migration_001_initial_schema),
    (2, "002_detections_model_metadata_columns", _migration_002_detections_metadata),
)


class Database:
    """Own the SQLAlchemy engine, versioned migrations, and session lifecycle."""

    def __init__(self, database_path: str | Path) -> None:
        location = str(database_path)
        if location.startswith("sqlite:"):
            database_url = location
        elif location == ":memory:":
            database_url = "sqlite://"
        else:
            Path(location).parent.mkdir(parents=True, exist_ok=True)
            database_url = URL.create("sqlite", database=location)
        engine_options = {"future": True}
        if database_url == "sqlite://":
            engine_options.update(
                poolclass=StaticPool,
                connect_args={"check_same_thread": False},
            )
        elif str(database_url).startswith("sqlite:"):
            engine_options["connect_args"] = {
                "check_same_thread": False,
                "timeout": 5,
            }
        self.engine: Engine = create_engine(database_url, **engine_options)
        self._session_factory = sessionmaker(
            bind=self.engine,
            expire_on_commit=False,
        )
        self.initialize()

    @contextmanager
    def session(self) -> Generator[Session, None, None]:
        session = self._session_factory()
        try:
            yield session
            session.commit()
        except Exception:
            session.rollback()
            raise
        finally:
            session.close()

    def initialize(self) -> None:
        SchemaMigration.__table__.create(self.engine, checkfirst=True)
        with self.engine.begin() as connection:
            applied = set(
                connection.scalars(select(SchemaMigration.version)).all()
            )
            for version, name, migration_fn in MIGRATIONS:
                if version in applied:
                    continue
                migration_fn(self.engine, connection)
                connection.execute(
                    SchemaMigration.__table__.insert().values(
                        version=version,
                        name=name,
                        applied_at=datetime.now(timezone.utc).isoformat(
                            timespec="seconds"
                        ),
                    )
                )

    def applied_migrations(self) -> list[dict[str, object]]:
        with self.session() as session:
            rows = session.scalars(
                select(SchemaMigration).order_by(SchemaMigration.version.asc())
            ).all()
        return [
            {
                "version": row.version,
                "name": row.name,
                "applied_at": row.applied_at,
            }
            for row in rows
        ]
