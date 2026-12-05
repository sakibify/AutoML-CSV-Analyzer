"""Live model loading, HMAC verification, LRU caching, schema validation, and rate limiting."""

from __future__ import annotations

import hashlib
import hmac
import importlib.metadata
import json
import logging
import math
import os
import platform
import re
import secrets
import shutil
import threading
import time
import uuid
from collections import OrderedDict, deque
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.pipeline import Pipeline

from app.core.config import Settings

logger = logging.getLogger(__name__)

UUID4_PATTERN = re.compile(
    r"^[0-9a-f]{8}-[0-9a-f]{4}-4[0-9a-f]{3}-[89ab][0-9a-f]{3}-[0-9a-f]{12}$",
    re.IGNORECASE,
)

_IO_LOCK = threading.RLock()


class InvalidJobIdError(ValueError):
    """Raised when a job_id is not a valid UUID4."""


class JobNotFoundError(KeyError):
    """Raised when a job_id does not exist."""


class JobExpiredError(KeyError):
    """Raised when a job has exceeded its retention period."""


class JobNotReadyError(RuntimeError):
    """Raised when prediction or schema is requested before training finishes."""


class PredictValidationError(ValueError):
    """Raised when /predict input fails schema validation."""

    def __init__(self, errors: dict[str, str]) -> None:
        self.errors = errors
        super().__init__("Validation failed")


class RateLimitExceededError(RuntimeError):
    """Raised when an IP exceeds the configured per-minute /predict limit."""


def validate_job_uuid(job_id: str) -> str:
    """Strictly validate that job_id is a canonical UUID4 string before building any path."""
    if not isinstance(job_id, str) or not UUID4_PATTERN.match(job_id):
        raise InvalidJobIdError("Invalid job id")
    return job_id.lower()


def resolve_job_dir_safe(jobs_dir: Path, job_id: str) -> Path:
    """Validate UUID4 and confirm the resulting directory cannot escape jobs_dir."""
    valid_id = validate_job_uuid(job_id)
    root = jobs_dir.resolve()
    candidate = (root / valid_id).resolve()
    if candidate.parent != root:
        raise InvalidJobIdError("Invalid job id")
    return candidate


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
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


def read_json(path: Path) -> dict[str, Any] | None:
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


def _package_version(dist_name: str) -> str | None:
    try:
        return importlib.metadata.version(dist_name)
    except importlib.metadata.PackageNotFoundError:
        return None


def collect_runtime_versions() -> dict[str, str | None]:
    """Return installed runtime versions of Python and ML libraries."""
    return {
        "python": platform.python_version(),
        "scikit-learn": _package_version("scikit-learn"),
        "xgboost": _package_version("xgboost"),
        "lightgbm": _package_version("lightgbm"),
    }


def get_or_create_server_secret(jobs_dir: Path) -> str:
    """Load or generate a server-local HMAC secret used to sign serialized models."""
    secret_path = jobs_dir / ".server_secret"
    with _IO_LOCK:
        jobs_dir.mkdir(parents=True, exist_ok=True)
        if secret_path.exists():
            existing = secret_path.read_text(encoding="utf-8").strip()
            if existing:
                return existing
        secret = secrets.token_hex(32)
        secret_path.write_text(secret, encoding="utf-8")
        return secret


def compute_file_hmac(secret: str, file_path: Path) -> str:
    """Compute SHA-256 HMAC over a serialized artifact."""
    mac = hmac.new(secret.encode("utf-8"), digestmod=hashlib.sha256)
    with file_path.open("rb") as fh:
        while True:
            chunk = fh.read(65536)
            if not chunk:
                break
            mac.update(chunk)
    return mac.hexdigest()


def record_expired_jobs(jobs_dir: Path, job_ids: list[str]) -> None:
    """Persist a bounded log of expired job IDs so clients receive 404 JOB_EXPIRED."""
    if not job_ids:
        return
    expired_path = jobs_dir / ".expired_jobs.json"
    with _IO_LOCK:
        data = read_json(expired_path) or {"expired": []}
        existing = list(data.get("expired", []))
        existing_set = set(existing)
        for jid in job_ids:
            if jid not in existing_set:
                existing.append(jid)
                existing_set.add(jid)
        # Bound list size to last 5000 entries
        if len(existing) > 5000:
            existing = existing[-5000:]
        atomic_write_json(expired_path, {"expired": existing})


def is_recorded_expired(jobs_dir: Path, job_id: str) -> bool:
    expired_path = jobs_dir / ".expired_jobs.json"
    data = read_json(expired_path)
    if not data:
        return False
    return job_id in set(data.get("expired", []))


def check_and_handle_expiration(settings: Settings, job_id: str) -> Path:
    """Verify job directory exists and is not expired; raise typed errors otherwise."""
    jdir = resolve_job_dir_safe(settings.jobs_dir, job_id)
    valid_id = jdir.name

    if not jdir.exists():
        if is_recorded_expired(settings.jobs_dir, valid_id):
            raise JobExpiredError("Expired")
        raise JobNotFoundError(f"Job '{valid_id}' not found.")

    meta = read_json(jdir / "meta.json")
    created_epoch = (
        float(meta["created_at_epoch"])
        if meta and "created_at_epoch" in meta
        else jdir.stat().st_mtime
    )
    cutoff = time.time() - (settings.job_retention_hours * 3600)
    if created_epoch < cutoff:
        shutil.rmtree(jdir, ignore_errors=True)
        record_expired_jobs(settings.jobs_dir, [valid_id])
        raise JobExpiredError("Expired")

    return jdir


class SlidingWindowRateLimiter:
    """Per-IP sliding-window rate limiter for /predict requests."""

    def __init__(self, max_requests: int = 60, window_seconds: float = 60.0) -> None:
        self.max_requests = max(1, max_requests)
        self.window_seconds = float(window_seconds)
        self._hits: dict[str, deque[float]] = {}
        self._lock = threading.Lock()

    def check(self, client_key: str) -> None:
        now = time.monotonic()
        cutoff = now - self.window_seconds
        with self._lock:
            bucket = self._hits.setdefault(client_key, deque())
            while bucket and bucket[0] <= cutoff:
                bucket.popleft()
            if len(bucket) >= self.max_requests:
                raise RateLimitExceededError("Too many requests")
            bucket.append(now)


class PredictionService:
    """Lazy-loading, LRU-cached, schema-validated inference service."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self._cache: OrderedDict[str, tuple[Pipeline, dict[str, Any]]] = OrderedDict()
        self._lock = threading.RLock()

    def clear_cache(self) -> None:
        with self._lock:
            self._cache.clear()

    def evict(self, job_id: str) -> None:
        with self._lock:
            self._cache.pop(job_id.lower(), None)

    def _verify_and_load_from_disk(self, jdir: Path) -> tuple[Pipeline, dict[str, Any]]:
        status_data = read_json(jdir / "status.json")
        if not status_data or status_data.get("status") != "done":
            raise JobNotReadyError("Job not ready")

        model_path = jdir / "model.joblib"
        schema_path = jdir / "schema.json"
        meta_path = jdir / "meta.json"
        if not model_path.exists() or not schema_path.exists():
            raise JobNotReadyError("Job not ready")

        root = self.settings.jobs_dir.resolve()
        resolved_model = model_path.resolve()
        if root not in resolved_model.parents:
            raise InvalidJobIdError("Invalid model path")

        meta = read_json(meta_path) or {}
        expected_hmac = meta.get("model_hmac")
        if not expected_hmac or not isinstance(expected_hmac, str):
            raise JobNotReadyError("Model signature missing")

        secret = get_or_create_server_secret(self.settings.jobs_dir)
        actual_hmac = compute_file_hmac(secret, resolved_model)
        if not hmac.compare_digest(expected_hmac, actual_hmac):
            raise JobNotReadyError("Model integrity verification failed")

        # Warn on runtime library version differences
        saved_versions = meta.get("versions") or {}
        current_versions = collect_runtime_versions()
        for lib_name, current_ver in current_versions.items():
            saved_ver = saved_versions.get(lib_name) if saved_versions else meta.get(lib_name)
            if saved_ver is not None and current_ver is not None and str(saved_ver) != str(current_ver):
                logger.warning(
                    "Version mismatch loading model for job %s (%s: saved=%s, current=%s)",
                    jdir.name,
                    lib_name,
                    saved_ver,
                    current_ver,
                )

        schema = read_json(schema_path)
        if not schema:
            raise JobNotReadyError("Schema unavailable")

        pipeline = joblib.load(resolved_model)
        return pipeline, schema

    def _get_pipeline_and_schema(self, job_id: str) -> tuple[Pipeline, dict[str, Any]]:
        try:
            jdir = check_and_handle_expiration(self.settings, job_id)
        except JobExpiredError:
            self.evict(job_id)
            raise

        valid_id = jdir.name
        with self._lock:
            cached = self._cache.get(valid_id)
            if cached is not None:
                self._cache.move_to_end(valid_id)
                return cached

        pipeline, schema = self._verify_and_load_from_disk(jdir)

        with self._lock:
            self._cache[valid_id] = (pipeline, schema)
            self._cache.move_to_end(valid_id)
            while len(self._cache) > max(1, self.settings.model_cache_size):
                self._cache.popitem(last=False)

        return pipeline, schema

    def get_schema(self, job_id: str) -> dict[str, Any]:
        try:
            jdir = check_and_handle_expiration(self.settings, job_id)
        except JobExpiredError:
            self.evict(job_id)
            raise

        valid_id = jdir.name
        with self._lock:
            cached = self._cache.get(valid_id)
            if cached is not None:
                self._cache.move_to_end(valid_id)
                return cached[1]

        status_data = read_json(jdir / "status.json")
        if not status_data or status_data.get("status") != "done":
            raise JobNotReadyError("Job not ready")

        schema = read_json(jdir / "schema.json")
        if not schema:
            raise JobNotReadyError("Schema unavailable")
        return schema

    def predict(self, job_id: str, raw_payload: Any) -> dict[str, Any]:
        pipeline, schema = self._get_pipeline_and_schema(job_id)

        if not isinstance(raw_payload, dict) or not isinstance(raw_payload.get("values"), dict):
            raise PredictValidationError({"values": "Invalid request"})

        values: dict[str, Any] = raw_payload["values"]
        features: list[dict[str, Any]] = schema.get("features", [])
        feature_map = {f["name"]: f for f in features}

        errors: dict[str, str] = {}
        warnings: list[str] = []
        row: dict[str, Any] = {}

        for key in values:
            if key not in feature_map:
                errors[str(key)] = "Unknown field"

        for feat in features:
            name = feat["name"]
            ftype = feat["type"]
            nullable = bool(feat.get("nullable", False))
            raw_val = values.get(name, None)

            is_missing = raw_val is None or (isinstance(raw_val, str) and raw_val.strip() == "")
            if is_missing:
                if not nullable:
                    if ftype == "numeric":
                        errors[name] = "Enter a number"
                    elif ftype == "categorical":
                        errors[name] = "Select an option"
                    else:
                        errors[name] = "Required"
                else:
                    row[name] = np.nan
                continue

            if ftype == "numeric":
                if isinstance(raw_val, bool):
                    errors[name] = "Enter a number"
                    continue
                try:
                    num_val = float(raw_val)
                except (TypeError, ValueError):
                    errors[name] = "Enter a number"
                    continue
                if not math.isfinite(num_val):
                    errors[name] = "Enter a number"
                    continue
                row[name] = num_val

            elif ftype == "categorical":
                if isinstance(raw_val, bool):
                    str_val = "true" if raw_val else "false"
                elif isinstance(raw_val, (str, int, float)):
                    if isinstance(raw_val, float) and not math.isfinite(raw_val):
                        errors[name] = "Select an option"
                        continue
                    str_val = str(raw_val).strip()
                    if isinstance(raw_val, float) and raw_val.is_integer():
                        # Preserve clean string when client sends e.g. 1.0 vs "1"
                        int_str = str(int(raw_val))
                        categories = feat.get("categories") or []
                        if int_str in categories and str_val not in categories:
                            str_val = int_str
                else:
                    errors[name] = "Select an option"
                    continue

                categories = feat.get("categories") or []
                if categories and str_val not in categories:
                    # Also handle case-normalized boolean strings
                    lowered = str_val.lower()
                    if set(categories).issubset({"true", "false"}) and lowered in ("true", "false"):
                        str_val = lowered
                    else:
                        warnings.append(f"Unseen category '{str_val}' for '{name}'.")
                row[name] = str_val

            else:  # text
                if isinstance(raw_val, (dict, list)):
                    errors[name] = "Required"
                    continue
                row[name] = str(raw_val).strip()

        if errors:
            raise PredictValidationError(errors)

        ordered_cols = [feat["name"] for feat in features]
        df_one = pd.DataFrame([row], columns=ordered_cols)

        problem_type = schema.get("problem_type")
        if problem_type == "classification":
            pred_label = str(pipeline.predict(df_one)[0])
            classes = [str(c) for c in (schema.get("classes") or [])]

            if hasattr(pipeline, "predict_proba"):
                probs_raw = np.asarray(pipeline.predict_proba(df_one)[0], dtype=float)
            else:
                probs_raw = np.zeros(len(classes), dtype=float)
                if pred_label in classes:
                    probs_raw[classes.index(pred_label)] = 1.0

            probs_raw = np.nan_to_num(probs_raw, nan=0.0, posinf=0.0, neginf=0.0)
            total_p = float(probs_raw.sum())
            if total_p > 0:
                probs_norm = probs_raw / total_p
            else:
                probs_norm = np.full(len(classes), 1.0 / max(1, len(classes)))

            prob_list = [
                {"label": lbl, "p": round(float(p), 6)}
                for lbl, p in zip(classes, probs_norm)
            ]
            prob_list.sort(key=lambda item: item["p"], reverse=True)
            prob_map = {lbl: float(p) for lbl, p in zip(classes, probs_norm)}
            confidence = round(float(prob_map.get(pred_label, float(np.max(probs_norm)))), 6)

            return {
                "problem_type": "classification",
                "prediction": pred_label,
                "confidence": confidence,
                "probabilities": prob_list,
                "warnings": warnings,
            }

        pred_value = float(pipeline.predict(df_one)[0])
        if not math.isfinite(pred_value):
            raise RuntimeError("Model produced a non-finite prediction.")
        return {
            "problem_type": "regression",
            "prediction": round(pred_value, 6),
            "warnings": warnings,
        }
