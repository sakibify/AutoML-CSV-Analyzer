"""FastAPI routes for CSV job creation, polling, schema inspection, live prediction, and health checks."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from fastapi.responses import JSONResponse
from pydantic import BaseModel

from app.services.detect import DatasetValidationError
from app.services.jobs import JobManager
from app.services.predict import (
    InvalidJobIdError,
    JobExpiredError,
    JobNotFoundError,
    JobNotReadyError,
    PredictValidationError,
    PredictionService,
    RateLimitExceededError,
    SlidingWindowRateLimiter,
)
from app.services.train import HAS_LIGHTGBM, HAS_XGBOOST

router = APIRouter()


class JobCreatedResponse(BaseModel):
    job_id: str


class JobStatusResponse(BaseModel):
    job_id: str
    status: Literal["queued", "running", "done", "failed"]
    progress: str
    result: dict[str, Any] | None = None
    error: str | None = None


def _get_job_manager(request: Request) -> JobManager:
    return request.app.state.job_manager


def _get_prediction_service(request: Request) -> PredictionService:
    return request.app.state.prediction_service


def _get_rate_limiter(request: Request) -> SlidingWindowRateLimiter:
    return request.app.state.predict_limiter


def _client_ip(request: Request) -> str:
    forwarded = request.headers.get("x-forwarded-for")
    if forwarded:
        first = forwarded.split(",")[0].strip()
        if first:
            return first
    if request.client and request.client.host:
        return request.client.host
    return "unknown"


@router.get("/health")
async def health_check(request: Request) -> dict[str, Any]:
    settings = request.app.state.settings
    return {
        "status": "ok",
        "service": settings.project_name,
        "max_upload_mb": settings.max_upload_mb,
        "optional_libraries": {
            "xgboost": HAS_XGBOOST,
            "lightgbm": HAS_LIGHTGBM,
        },
    }


@router.post("/jobs", response_model=JobCreatedResponse, status_code=status.HTTP_202_ACCEPTED)
async def create_job(
    request: Request,
    file: UploadFile = File(...),
    target_column: str | None = Form(default=None),
    f1_average: Literal["weighted", "macro"] = Form(default="weighted"),
) -> JobCreatedResponse:
    manager = _get_job_manager(request)
    max_bytes = manager.settings.max_upload_bytes

    chunks: list[bytes] = []
    total_read = 0
    chunk_size = 1024 * 1024  # 1 MB
    while True:
        chunk = await file.read(chunk_size)
        if not chunk:
            break
        total_read += len(chunk)
        if total_read > max_bytes:
            raise HTTPException(
                status_code=status.HTTP_413_CONTENT_TOO_LARGE,
                detail=f"Uploaded file exceeds the maximum allowed size of {manager.settings.max_upload_mb} MB.",
            )
        chunks.append(chunk)

    raw_bytes = b"".join(chunks)

    try:
        job_id = manager.create_job_from_bytes(
            filename=file.filename,
            raw_bytes=raw_bytes,
            target_column=target_column,
            f1_average=f1_average,
        )
    except DatasetValidationError as exc:
        raise HTTPException(status_code=status.HTTP_400_BAD_REQUEST, detail=str(exc)) from exc

    return JobCreatedResponse(job_id=job_id)


@router.get("/jobs/{job_id}", response_model=JobStatusResponse)
async def get_job_status(job_id: str, request: Request) -> Any:
    manager = _get_job_manager(request)
    try:
        payload = manager.get_job(job_id)
    except JobExpiredError:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_EXPIRED", "detail": "Expired"},
        )
    except (InvalidJobIdError, JobNotFoundError, KeyError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_NOT_FOUND", "detail": "Job not found"},
        )
    return JobStatusResponse(**payload)


@router.delete("/jobs/{job_id}", response_model=JobStatusResponse)
async def cancel_job(job_id: str, request: Request) -> Any:
    manager = _get_job_manager(request)
    try:
        payload = manager.cancel_job(job_id)
    except JobExpiredError:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_EXPIRED", "detail": "Expired"},
        )
    except (InvalidJobIdError, JobNotFoundError, KeyError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_NOT_FOUND", "detail": "Job not found"},
        )
    return JobStatusResponse(**payload)


@router.get("/jobs/{job_id}/schema")
async def get_job_schema(job_id: str, request: Request) -> Any:
    service = _get_prediction_service(request)
    try:
        return service.get_schema(job_id)
    except JobExpiredError:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_EXPIRED", "detail": "Expired"},
        )
    except (InvalidJobIdError, JobNotFoundError, KeyError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_NOT_FOUND", "detail": "Job not found"},
        )
    except JobNotReadyError:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"code": "JOB_NOT_READY", "detail": "Job not ready"},
        )


@router.post("/jobs/{job_id}/predict")
async def predict_job(job_id: str, request: Request) -> Any:
    limiter = _get_rate_limiter(request)
    try:
        limiter.check(_client_ip(request))
    except RateLimitExceededError:
        return JSONResponse(
            status_code=status.HTTP_429_TOO_MANY_REQUESTS,
            content={"code": "RATE_LIMITED", "detail": "Too many requests"},
        )

    try:
        raw_payload = await request.json()
    except Exception:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"errors": {"values": "Invalid request"}},
        )

    service = _get_prediction_service(request)
    try:
        return service.predict(job_id, raw_payload)
    except JobExpiredError:
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_EXPIRED", "detail": "Expired"},
        )
    except (InvalidJobIdError, JobNotFoundError, KeyError):
        return JSONResponse(
            status_code=status.HTTP_404_NOT_FOUND,
            content={"code": "JOB_NOT_FOUND", "detail": "Job not found"},
        )
    except JobNotReadyError:
        return JSONResponse(
            status_code=status.HTTP_409_CONFLICT,
            content={"code": "JOB_NOT_READY", "detail": "Job not ready"},
        )
    except PredictValidationError as exc:
        return JSONResponse(
            status_code=status.HTTP_422_UNPROCESSABLE_CONTENT,
            content={"errors": exc.errors},
        )
