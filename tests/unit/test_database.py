import sqlite3
import tempfile
import unittest
from pathlib import Path

from sqlalchemy import inspect

from backend.app.database.db import Database
from backend.app.database.repositories import DetectionRepository


class DetectionRepositoryTests(unittest.TestCase):
    def setUp(self):
        self.database = Database(":memory:")
        self.repository = DetectionRepository(self.database)
        self.result = {
            "classification": "safe",
            "confidence": 0.8,
            "probabilities": {"safe": 0.8, "malicious": 0.2},
            "model_used": "test-model",
        }

    def tearDown(self):
        self.database.engine.dispose()

    def test_create_list_delete_and_privacy_default(self):
        record = self.repository.add(self.result, "private text")
        items, total = self.repository.list(limit=10, offset=0)

        self.assertEqual(total, 1)
        self.assertEqual(items[0]["id"], record["id"])
        self.assertFalse(items[0]["prompt_stored"])
        self.assertIsNone(items[0]["prompt_text"])
        self.assertTrue(self.repository.delete(record["id"]))
        self.assertFalse(self.repository.delete(record["id"]))

    def test_opt_in_retention_and_parameterized_search(self):
        self.repository.add(self.result, "retained sample", store_prompt=True)

        matches, total = self.repository.list(
            limit=10,
            offset=0,
            query="' OR 1=1 --",
        )
        retained, retained_total = self.repository.list(
            limit=10,
            offset=0,
            query="retained sample",
        )

        self.assertEqual((matches, total), ([], 0))
        self.assertEqual(retained_total, 1)
        self.assertEqual(retained[0]["prompt_text"], "retained sample")

    def test_statistics_reflect_stored_rows(self):
        self.repository.add(self.result, "safe")

        statistics = self.repository.statistics()

        self.assertEqual(statistics["total_prompts_analyzed"], 1)
        self.assertEqual(statistics["classification_counts"]["safe"], 1)

    def test_persists_model_version_backend_and_review_state(self):
        self.result.update(
            {
                "model_version": "classical-v2",
                "model_backend": "transformer",
                "needs_review": True,
            }
        )

        self.repository.add(self.result, "private text")
        items, _ = self.repository.list(limit=10, offset=0)

        self.assertEqual(items[0]["model_version"], "classical-v2")
        self.assertEqual(items[0]["model_backend"], "transformer")
        self.assertTrue(items[0]["needs_review"])

    def test_initializes_new_columns_for_existing_sqlite_history(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "legacy.sqlite3"
            with sqlite3.connect(path) as connection:
                connection.execute(
                    "CREATE TABLE detections ("
                    "id INTEGER PRIMARY KEY, created_at TEXT NOT NULL, "
                    "classification TEXT NOT NULL, confidence FLOAT NOT NULL, "
                    "probabilities_json TEXT NOT NULL, model_used TEXT NOT NULL, "
                    "prompt_text TEXT)"
                )
                connection.execute(
                    "INSERT INTO detections VALUES "
                    "(1, '2026-01-01T00:00:00Z', 'safe', 0.9, "
                    "'{\"safe\":0.9,\"malicious\":0.1}', 'old-model', NULL)"
                )

            database = Database(path)
            repository = DetectionRepository(database)
            items, total = repository.list(limit=10, offset=0)
            database.engine.dispose()

        self.assertEqual(total, 1)
        self.assertEqual(items[0]["model_version"], "legacy")
        self.assertEqual(items[0]["model_backend"], "classical")
        self.assertFalse(items[0]["needs_review"])

    def test_versioned_migrations_are_recorded_and_idempotent(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "migrated.sqlite3"
            database = Database(path)
            first = database.applied_migrations()
            self.assertEqual([item["version"] for item in first], [1, 2])
            self.assertNotIn("gateway_events", inspect(database.engine).get_table_names())
            database.initialize()
            second = database.applied_migrations()
            self.assertEqual(first, second)
            database.engine.dispose()


if __name__ == "__main__":
    unittest.main()
