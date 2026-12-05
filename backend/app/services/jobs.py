"""Asynchronous job manager, local persistence, cancellation, and 24-hour retention cleanup."""

from __future__ import annotations

import os
import shutil
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

import joblib

from app.core.config import Settings
from app.services.detect import (
    DatasetValidationError,
    detect_dataset_and_problem,
    load_and_validate_csv,
    resolve_target_column,
    sanitize_filename,
)
from app.services.predict import (
    JobExpiredError,
    JobNotFoundError,
    atomic_write_json,
    check_and_handle_expiration,
    collect_runtime_versions,
    compute_file_hmac,
    get_or_create_server_secret,
    read_json,
    record_expired_jobs,
    resolve_job_dir_safe,
)
from app.services.preprocess import split_and_preprocess
from app.services.train import JobCancelledError, JobTimeoutError, train_and_select_best

JobStatus = Literal["queued", "running", "done", "failed"]


class TaskRunnerBackend(Protocol):
    """Pluggable task execution interface so Celery/Redis can replace local threads cleanly."""

    def submit(self, job_id: str, fn: Any, *args: Any, **kwargs: Any) -> None: ...

    def shutdown(self) -> None: ...


class ThreadPoolTaskBackend:
    """In-process ThreadPoolExecutor task runner suitable for single-server deployments."""

    def __init__(self, max_workers: int = 2) -> None:
        self._executor = ThreadPoolExecutor(max_workers=max_workers, thread_name_prefix="automl-worker")
        self._futures: dict[str, Future[Any]] = {}
        self._lock = threading.Lock()

    def submit(self, job_id: str, fn: Any, *args: Any, **kwargs: Any) -> None:
        future = self._executor.submit(fn, *args, **kwargs)
        with self._lock:
            self._futures[job_id] = future

    def cancel_queued(self, job_id: str) -> bool:
        with self._lock:
            fut = self._futures.get(job_id)
        if fut is not None:
            return fut.cancel()
        return False

    def shutdown(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)


class JobManager:
    """Coordinates CSV job creation, status tracking, ML execution, and 24h cleanup."""

    def __init__(
        self,
        settings: Settings,
        backend: TaskRunnerBackend | None = None,
        on_evict: Callable[[str], None] | None = None,
    ) -> None:
        self.settings = settings
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._backend = backend or ThreadPoolTaskBackend(max_workers=settings.worker_concurrency)
        self._on_evict = on_evict
        self._cancelled_jobs: set[str] = set()
        self._active_jobs: set[str] = set()
        self._lock = threading.Lock()

    def set_on_evict(self, callback: Callable[[str], None]) -> None:
        self._on_evict = callback

    def job_dir(self, job_id: str) -> Path:
        return resolve_job_dir_safe(self.settings.jobs_dir, job_id)

    def cleanup_expired_jobs(self) -> int:
        """Delete job folders older than configured retention hours."""
        if not self.settings.jobs_dir.exists():
            return 0

        cutoff = time.time() - (self.settings.job_retention_hours * 3600)
        removed_ids: list[str] = []
        for entry in self.settings.jobs_dir.iterdir():
            if not entry.is_dir():
                continue
            with self._lock:
                if entry.name in self._active_jobs:
                    continue

            meta = read_json(entry / "meta.json")
            created_epoch = (
                float(meta["created_at_epoch"])
                if meta and "created_at_epoch" in meta
                else entry.stat().st_mtime
            )
            if created_epoch < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed_ids.append(entry.name)
                if self._on_evict:
                    self._on_evict(entry.name)

        if removed_ids:
            record_expired_jobs(self.settings.jobs_dir, removed_ids)
        return len(removed_ids)

    def create_job_from_bytes(
        self,
        *,
        filename: str | None,
        raw_bytes: bytes,
        target_column: str | None = None,
        f1_average: Literal["weighted", "macro"] = "weighted",
    ) -> str:
        """Validate uploaded CSV immediately, persist job files, and dispatch background worker."""
        self.cleanup_expired_jobs()

        safe_filename = sanitize_filename(filename)

        if len(raw_bytes) == 0:
            raise DatasetValidationError("Uploaded CSV file is empty (0 bytes).")
        if len(raw_bytes) > self.settings.max_upload_bytes:
            raise DatasetValidationError(
                f"File size ({len(raw_bytes) / (1024 * 1024):.1f} MB) exceeds the "
                f"{self.settings.max_upload_mb} MB upload limit."
            )

        job_id = str(uuid.uuid4())
        jdir = self.job_dir(job_id)
        jdir.mkdir(parents=True, exist_ok=True)
        csv_path = jdir / "upload.csv"

        try:
            csv_path.write_bytes(raw_bytes)
            df = load_and_validate_csv(
                csv_path,
                min_rows=self.settings.min_rows,
                min_cols=self.settings.min_cols,
                max_upload_bytes=self.settings.max_upload_bytes,
            )
            if target_column and target_column.strip():
                resolve_target_column(df, target_column)
        except Exception:
            shutil.rmtree(jdir, ignore_errors=True)
            raise

        now_iso = datetime.now(timezone.utc).isoformat()
        atomic_write_json(
            jdir / "meta.json",
            {
                "job_id": job_id,
                "original_filename": safe_filename,
                "target_column": target_column.strip() if target_column and target_column.strip() else None,
                "f1_average": f1_average,
                "created_at": now_iso,
                "created_at_epoch": time.time(),
                "versions": collect_runtime_versions(),
            },
        )
        self._write_status(job_id, status="queued", progress="Job queued for analysis...", error=None)

        with self._lock:
            self._active_jobs.add(job_id)

        self._backend.submit(
            job_id,
            self._execute_job,
            job_id,
            csv_path,
            target_column.strip() if target_column and target_column.strip() else None,
            f1_average,
        )
        return job_id

    def _write_status(
        self,
        job_id: str,
        *,
        status: JobStatus,
        progress: str,
        error: str | None = None,
    ) -> None:
        jdir = self.job_dir(job_id)
        if not jdir.exists():
            return
        atomic_write_json(
            jdir / "status.json",
            {
                "status": status,
                "progress": progress,
                "error": error,
                "updated_at": datetime.now(timezone.utc).isoformat(),
            },
        )

    def is_cancelled(self, job_id: str) -> bool:
        with self._lock:
            return job_id in self._cancelled_jobs

    def cancel_job(self, job_id: str) -> dict[str, Any]:
        """Request cancellation of a queued or running job."""
        try:
            jdir = check_and_handle_expiration(self.settings, job_id)
        except JobExpiredError:
            if self._on_evict:
                self._on_evict(job_id)
            raise

        with self._lock:
            self._cancelled_jobs.add(jdir.name)

        if isinstance(self._backend, ThreadPoolTaskBackend):
            self._backend.cancel_queued(jdir.name)

        current = self.get_job(jdir.name)
        if current["status"] in ("queued", "running"):
            self._write_status(
                jdir.name,
                status="failed",
                progress="Cancelled by user.",
                error="Job was cancelled by user.",
            )
        return self.get_job(jdir.name)

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Read current status and (if completed) result payload for a job."""
        try:
            jdir = check_and_handle_expiration(self.settings, job_id)
        except JobExpiredError:
            if self._on_evict:
                self._on_evict(job_id)
            raise

        status_data = read_json(jdir / "status.json") or {
            "status": "queued",
            "progress": "Initializing...",
            "error": None,
        }
        result_data = read_json(jdir / "result.json") if status_data.get("status") == "done" else None
        if isinstance(result_data, dict):
            if "schema" not in result_data:
                schema_data = read_json(jdir / "schema.json")
                if schema_data is not None:
                    result_data["schema"] = schema_data
            if "predict_available" not in result_data:
                result_data["predict_available"] = (jdir / "model.joblib").exists()

        return {
            "job_id": jdir.name,
            "status": status_data.get("status", "queued"),
            "progress": status_data.get("progress", ""),
            "result": result_data,
            "error": status_data.get("error"),
        }

    def _execute_job(
        self,
        job_id: str,
        csv_path: Path,
        requested_target: str | None,
        f1_average: Literal["weighted", "macro"],
    ) -> None:
        """Background worker body executing detection, preprocessing, training, and persistence."""
        try:
            if self.is_cancelled(job_id):
                raise JobCancelledError("Job was cancelled by user.")

            self._write_status(job_id, status="running", progress="Loading CSV and detecting problem type...")
            df = load_and_validate_csv(
                csv_path,
                min_rows=self.settings.min_rows,
                min_cols=self.settings.min_cols,
                max_upload_bytes=self.settings.max_upload_bytes,
            )

            detection = detect_dataset_and_problem(
                df,
                requested_target=requested_target,
                max_rows_sample=self.settings.max_rows_sample,
            )

            if self.is_cancelled(job_id):
                raise JobCancelledError("Job was cancelled by user.")

            self._write_status(
                job_id,
                status="running",
                progress=(
                    f"Detected {detection.problem_type} on target '{detection.target_column}'. "
                    "Splitting 80/20 and fitting preprocessing pipeline..."
                ),
            )

            prepared = split_and_preprocess(
                detection.dataframe,
                target_column=detection.target_column,
                problem_type=detection.problem_type,
                initial_dropped_columns=detection.dropped_columns,
                initial_report_notes=detection.report_notes,
                initial_warnings=detection.warnings,
            )

            def on_progress(message: str) -> None:
                if not self.is_cancelled(job_id):
                    self._write_status(job_id, status="running", progress=message)

            summary = train_and_select_best(
                prepared,
                problem_type=detection.problem_type,
                total_rows=len(detection.dataframe),
                f1_average=f1_average,
                model_timeout_seconds=float(self.settings.model_timeout_seconds),
                job_timeout_seconds=float(self.settings.job_timeout_seconds),
                progress_callback=on_progress,
                cancel_check=lambda: self.is_cancelled(job_id),
            )

            jdir = self.job_dir(job_id)

            # Persist model.joblib (unified preprocessor + fitted best model) and schema.json
            model_path = jdir / "model.joblib"
            tmp_model = jdir / f"model.{uuid.uuid4().hex[:8]}.tmp"
            joblib.dump(summary.serving_pipeline, tmp_model)
            os.replace(tmp_model, model_path)

            atomic_write_json(jdir / "schema.json", prepared.schema)

            versions = collect_runtime_versions()
            secret = get_or_create_server_secret(self.settings.jobs_dir)
            model_hmac = compute_file_hmac(secret, model_path)
            existing_meta = read_json(jdir / "meta.json") or {
                "job_id": job_id,
                "created_at_epoch": time.time(),
            }
            existing_meta["versions"] = versions
            existing_meta.update({k: v for k, v in versions.items()})
            existing_meta["model_hmac"] = model_hmac
            atomic_write_json(jdir / "meta.json", existing_meta)

            result_payload: dict[str, Any] = {
                "problem_type": detection.problem_type,
                "target_column": detection.target_column,
                "reasoning": detection.reasoning,
                "dataset_info": {
                    "rows": detection.original_rows,
                    "columns": detection.original_columns,
                    "analyzed_rows": len(detection.dataframe),
                    "feature_count_after_encoding": len(prepared.feature_names),
                    "dropped_columns": prepared.dropped_columns,
                },
                "preprocessing_report": prepared.preprocessing_report + summary.extra_notes,
                "best_model": summary.best_model,
                "leaderboard": summary.leaderboard,
                "feature_importance": summary.feature_importance,
                "confusion_matrix": summary.confusion_matrix,
                "predictions_sample": summary.predictions_sample,
                "warnings": summary.warnings,
                "schema": prepared.schema,
                "predict_available": True,
            }

            atomic_write_json(jdir / "result.json", result_payload)
            self._write_status(
                job_id,
                status="done",
                progress=f"Completed! Best model: {summary.best_model['name']}.",
                error=None,
            )
        except JobCancelledError as exc:
            self._write_status(job_id, status="failed", progress="Cancelled by user.", error=str(exc))
        except (DatasetValidationError, JobTimeoutError) as exc:
            self._write_status(job_id, status="failed", progress="Analysis failed.", error=str(exc))
        except Exception as exc:
            self._write_status(
                job_id,
                status="failed",
                progress="Analysis encountered an unexpected error.",
                error=f"{type(exc).__name__}: {exc}",
            )
        finally:
            with self._lock:
                self._active_jobs.discard(job_id)
                self._cancelled_jobs.discard(job_id)

    def shutdown(self) -> None:
        self._backend.shutdown()
