"""FastAPI application entrypoint for AgriIntel."""

from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from backend.app.api.routers import (
    auth,
    causal,
    crop,
    farmers,
    predictive,
    recommendations,
    reports,
)
from backend.app.core.config import settings
from backend.app.core.exceptions import register_exception_handlers


def create_app() -> FastAPI:
    app = FastAPI(
        title=settings.app_name,
        version=settings.app_version,
        description="Intelligent Agricultural Decision Support API (Predictive ML + Causal ML).",
    )
    app.add_middleware(
        CORSMiddleware,
        allow_origins=list(settings.cors_origins),
        allow_credentials=True,
        allow_methods=["*"],
        allow_headers=["*"],
    )
    register_exception_handlers(app)

    @app.get("/health", tags=["Health"])
    def healthcheck() -> dict[str, str]:
        return {"status": "ok", "service": settings.app_name, "version": settings.app_version}

    app.include_router(auth.router)
    app.include_router(farmers.router)
    app.include_router(predictive.router)
    app.include_router(causal.router)
    app.include_router(crop.router)
    app.include_router(recommendations.router)
    app.include_router(reports.router)
    return app


app = create_app()
