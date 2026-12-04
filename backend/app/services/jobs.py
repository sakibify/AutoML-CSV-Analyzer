"""Asynchronous job manager, local persistence, cancellation, and 24-hour retention cleanup."""

from __future__ import annotations

import json
import os
import shutil
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Literal, Protocol

from app.core.config import Settings
from app.services.detect import (
    DatasetValidationError,
    detect_dataset_and_problem,
    load_and_validate_csv,
    resolve_target_column,
    sanitize_filename,
)
from app.services.preprocess import split_and_preprocess
from app.services.train import JobCancelledError, JobTimeoutError, train_and_select_best

JobStatus = Literal["queued", "running", "done", "failed"]


_IO_LOCK = threading.RLock()


def _atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    """Write JSON atomically with Windows-safe retry around os.replace."""
    with _IO_LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp_path = path.with_suffix(f".{uuid.uuid4().hex[:8]}.tmp")
        data = json.dumps(payload, indent=2, ensure_ascii=False)
        tmp_path.write_text(data, encoding="utf-8")
        last_err: PermissionError | None = None
        for _ in range(10):
            try:
                os.replace(tmp_path, path)
                return
            except PermissionError as exc:
                last_err = exc
                time.sleep(0.02)
        try:
            path.write_text(data, encoding="utf-8")
            tmp_path.unlink(missing_ok=True)
        except Exception:
            tmp_path.unlink(missing_ok=True)
            if last_err is not None:
                raise last_err


def _read_json(path: Path) -> dict[str, Any] | None:
    with _IO_LOCK:
        if not path.exists():
            return None
        for _ in range(5):
            try:
                return json.loads(path.read_text(encoding="utf-8"))
            except PermissionError:
                time.sleep(0.015)
            except Exception:
                return None
        return None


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

    def __init__(self, settings: Settings, backend: TaskRunnerBackend | None = None) -> None:
        self.settings = settings
        self.settings.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._backend = backend or ThreadPoolTaskBackend(max_workers=settings.worker_concurrency)
        self._cancelled_jobs: set[str] = set()
        self._active_jobs: set[str] = set()
        self._lock = threading.Lock()

    def job_dir(self, job_id: str) -> Path:
        safe_id = "".join(ch for ch in job_id if ch.isalnum() or ch == "-")
        if not safe_id or safe_id != job_id:
            raise KeyError(f"Invalid job id: {job_id}")
        return self.settings.jobs_dir / safe_id

    def cleanup_expired_jobs(self) -> int:
        """Delete job folders older than configured retention hours."""
        if not self.settings.jobs_dir.exists():
            return 0

        cutoff = time.time() - (self.settings.job_retention_hours * 3600)
        removed = 0
        for entry in self.settings.jobs_dir.iterdir():
            if not entry.is_dir():
                continue
            with self._lock:
                if entry.name in self._active_jobs:
                    continue

            meta = _read_json(entry / "meta.json")
            created_epoch = (
                float(meta["created_at_epoch"])
                if meta and "created_at_epoch" in meta
                else entry.stat().st_mtime
            )
            if created_epoch < cutoff:
                shutil.rmtree(entry, ignore_errors=True)
                removed += 1
        return removed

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
            # Validate requested target column up front if user specified one
            if target_column and target_column.strip():
                resolve_target_column(df, target_column)
        except Exception:
            shutil.rmtree(jdir, ignore_errors=True)
            raise

        now_iso = datetime.now(timezone.utc).isoformat()
        _atomic_write_json(
            jdir / "meta.json",
            {
                "job_id": job_id,
                "original_filename": safe_filename,
                "target_column": target_column.strip() if target_column and target_column.strip() else None,
                "f1_average": f1_average,
                "created_at": now_iso,
                "created_at_epoch": time.time(),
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
        _atomic_write_json(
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
        jdir = self.job_dir(job_id)
        if not jdir.exists():
            raise KeyError(f"Job '{job_id}' not found.")

        with self._lock:
            self._cancelled_jobs.add(job_id)

        if isinstance(self._backend, ThreadPoolTaskBackend):
            self._backend.cancel_queued(job_id)

        current = self.get_job(job_id)
        if current["status"] in ("queued", "running"):
            self._write_status(
                job_id,
                status="failed",
                progress="Cancelled by user.",
                error="Job was cancelled by user.",
            )
        return self.get_job(job_id)

    def get_job(self, job_id: str) -> dict[str, Any]:
        """Read current status and (if completed) result payload for a job."""
        jdir = self.job_dir(job_id)
        if not jdir.exists():
            raise KeyError(f"Job '{job_id}' not found.")

        status_data = _read_json(jdir / "status.json") or {
            "status": "queued",
            "progress": "Initializing...",
            "error": None,
        }
        result_data = _read_json(jdir / "result.json") if status_data.get("status") == "done" else None

        return {
            "job_id": job_id,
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
            }

            jdir = self.job_dir(job_id)
            _atomic_write_json(jdir / "result.json", result_payload)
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
