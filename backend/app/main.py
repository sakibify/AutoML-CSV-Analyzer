"""FastAPI application entrypoint for AutoML CSV Analyzer."""

from __future__ import annotations

import inspect
from collections.abc import AsyncIterator
from contextlib import asynccontextmanager
from typing import Any

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import Settings, get_settings
from app.services.jobs import JobManager
from app.services.predict import PredictionService, SlidingWindowRateLimiter


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        prediction_service = PredictionService(settings=settings)
        manager = JobManager(settings=settings, on_evict=prediction_service.evict)
        manager.cleanup_expired_jobs()
        app_instance.state.settings = settings
        app_instance.state.job_manager = manager
        app_instance.state.prediction_service = prediction_service
        app_instance.state.predict_limiter = SlidingWindowRateLimiter(
            max_requests=settings.predict_rate_limit_per_minute,
            window_seconds=60.0,
        )
        try:
            yield
        finally:
            manager.shutdown()

    extra_kwargs: dict[str, Any] = {}
    if "telemetry" in inspect.signature(FastAPI.__init__).parameters:
        extra_kwargs["telemetry"] = {
            "tracing": False,
            "metrics": False,
            "logs": False,
            "operation_spans": False,
            "auto_configure": False,
        }

    app = FastAPI(
        title=settings.project_name,
        version="1.0.0",
        description="Automated CSV problem detection, preprocessing, multi-model training, and evaluation API.",
        lifespan=lifespan,
        **extra_kwargs,
    )

    @app.get("/", include_in_schema=False)
    async def root() -> dict[str, str]:
        return {
            "service": settings.project_name,
            "status": "ok",
            "health": f"{settings.api_prefix}/health",
            "docs": "/docs",
        }

    allow_all = "*" in settings.cors_origins
    app.add_middleware(
        CORSMiddleware,
        allow_origins=["*"] if allow_all else settings.cors_origins,
        allow_credentials=not allow_all,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    app.include_router(api_router, prefix=settings.api_prefix)
    return app


app = create_app()
