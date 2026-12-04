"""Pytest configuration and shared fixtures for backend tests."""

from __future__ import annotations

import sys
from collections.abc import Generator
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))

from app.core.config import Settings  # noqa: E402
from app.main import create_app  # noqa: E402


@pytest.fixture()
def sample_data_dir() -> Path:
    return BACKEND_DIR.parent / "sample_data"


@pytest.fixture()
def client(tmp_path: Path) -> Generator[TestClient, None, None]:
    settings = Settings(
        jobs_dir=tmp_path / "jobs",
        max_upload_mb=2,  # small cap in tests so oversize rejection runs fast
        min_rows=30,
        min_cols=2,
        job_timeout_seconds=180,
        model_timeout_seconds=45,
        job_retention_hours=24,
    )
    app = create_app(custom_settings=settings)
    with TestClient(app) as test_client:
        yield test_client
