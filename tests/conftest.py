"""Shared pytest fixtures."""

import pytest


@pytest.fixture
def temporary_database_path(tmp_path):
    return tmp_path / "test-detections.sqlite3"
