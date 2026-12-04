"""FastAPI application entrypoint for AutoML CSV Analyzer."""

from __future__ import annotations

from collections.abc import AsyncIterator
from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from app.api.routes import router as api_router
from app.core.config import Settings, get_settings
from app.services.jobs import JobManager


def create_app(custom_settings: Settings | None = None) -> FastAPI:
    """Create and configure the FastAPI application instance."""
    settings = custom_settings or get_settings()

    @asynccontextmanager
    async def lifespan(app_instance: FastAPI) -> AsyncIterator[None]:
        manager = JobManager(settings=settings)
        manager.cleanup_expired_jobs()
        app_instance.state.settings = settings
        app_instance.state.job_manager = manager
        try:
            yield
        finally:
            manager.shutdown()

    app = FastAPI(
        title=settings.project_name,
        version="1.0.0",
        description="Automated CSV problem detection, preprocessing, multi-model training, and evaluation API.",
        lifespan=lifespan,
    )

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
