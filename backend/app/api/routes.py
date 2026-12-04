"""FastAPI routes for CSV job creation, polling, cancellation, and health checks."""

from __future__ import annotations

from typing import Any, Literal

from fastapi import APIRouter, File, Form, HTTPException, Request, UploadFile, status
from pydantic import BaseModel

from app.services.detect import DatasetValidationError
from app.services.jobs import JobManager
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

    # Read upload in chunks so oversized files are rejected without buffering unbounded RAM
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
async def get_job_status(job_id: str, request: Request) -> JobStatusResponse:
    manager = _get_job_manager(request)
    try:
        payload = manager.get_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.") from exc
    return JobStatusResponse(**payload)


@router.delete("/jobs/{job_id}", response_model=JobStatusResponse)
async def cancel_job(job_id: str, request: Request) -> JobStatusResponse:
    manager = _get_job_manager(request)
    try:
        payload = manager.cancel_job(job_id)
    except KeyError as exc:
        raise HTTPException(status_code=status.HTTP_404_NOT_FOUND, detail=f"Job '{job_id}' not found.") from exc
    return JobStatusResponse(**payload)
