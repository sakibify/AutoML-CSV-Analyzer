"""Application configuration loaded from environment variables."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path


def _default_jobs_dir() -> Path:
    repo_root = Path(__file__).resolve().parents[3]
    return repo_root / "data" / "jobs"


def _parse_cors_origins(raw: str) -> list[str]:
    origins = [item.strip() for item in raw.split(",") if item.strip()]
    return origins or ["http://localhost:5173", "http://127.0.0.1:5173"]


@dataclass(frozen=True)
class Settings:
    """Runtime settings for the AutoML CSV Analyzer backend."""

    project_name: str = "AutoML CSV Analyzer"
    api_prefix: str = "/api"
    max_upload_mb: int = 20
    min_rows: int = 30
    min_cols: int = 2
    max_rows_sample: int = 50_000
    job_timeout_seconds: int = 300
    model_timeout_seconds: int = 60
    job_retention_hours: int = 24
    worker_concurrency: int = 2
    model_cache_size: int = 8
    predict_rate_limit_per_minute: int = 60
    jobs_dir: Path = field(default_factory=_default_jobs_dir)
    cors_origins: list[str] = field(
        default_factory=lambda: [
            "http://localhost:5173",
            "http://127.0.0.1:5173",
            "http://localhost:3000",
            "http://127.0.0.1:3000",
        ]
    )

    @property
    def max_upload_bytes(self) -> int:
        return self.max_upload_mb * 1024 * 1024


def get_settings() -> Settings:
    """Build Settings from current environment variables."""
    jobs_dir_env = os.getenv("JOBS_DIR")
    cors_env = os.getenv(
        "CORS_ORIGINS",
        "http://localhost:5173,http://127.0.0.1:5173,http://localhost:3000,http://127.0.0.1:3000",
    )
    return Settings(
        project_name=os.getenv("PROJECT_NAME", "AutoML CSV Analyzer"),
        api_prefix=os.getenv("API_PREFIX", "/api"),
        max_upload_mb=int(os.getenv("MAX_UPLOAD_MB", "20")),
        min_rows=int(os.getenv("MIN_ROWS", "30")),
        min_cols=int(os.getenv("MIN_COLS", "2")),
        max_rows_sample=int(os.getenv("MAX_ROWS_SAMPLE", "50000")),
        job_timeout_seconds=int(os.getenv("JOB_TIMEOUT_SECONDS", "300")),
        model_timeout_seconds=int(os.getenv("MODEL_TIMEOUT_SECONDS", "60")),
        job_retention_hours=int(os.getenv("JOB_RETENTION_HOURS", "24")),
        worker_concurrency=int(os.getenv("WORKER_CONCURRENCY", "2")),
        model_cache_size=int(os.getenv("MODEL_CACHE_SIZE", "8")),
        predict_rate_limit_per_minute=int(os.getenv("PREDICT_RATE_LIMIT_PER_MINUTE", "60")),
        jobs_dir=Path(jobs_dir_env) if jobs_dir_env else _default_jobs_dir(),
        cors_origins=_parse_cors_origins(cors_env),
    )
