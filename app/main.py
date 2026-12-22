"""Builds the FastAPI app. The pipeline is passed in, so this file never picks a model or store."""

from fastapi import FastAPI

from app.api.errors import install_error_handling
from app.api.router import api_router
from app.core.config import Settings
from app.core.logging import configure_logging
from app.rag.pipeline import QueryPipeline


def create_app(
    query_pipeline: QueryPipeline,
    settings: Settings | None = None,
    setup_logging: bool = True,
) -> FastAPI:
    settings = settings or Settings.from_env()
    if setup_logging:
        configure_logging(settings.log_level, settings.log_json)
    app = FastAPI(title=settings.app_name)
    app.state.query_pipeline = query_pipeline
    app.state.settings = settings
    install_error_handling(app)
    app.include_router(api_router)
    return app
