"""Builds the FastAPI app. The pipeline is passed in, so this file never picks a model or store."""

from fastapi import FastAPI

from app.api.router import api_router
from app.core.config import Settings
from app.rag.pipeline import QueryPipeline


def create_app(query_pipeline: QueryPipeline, settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    app = FastAPI(title=settings.app_name)
    app.state.query_pipeline = query_pipeline
    app.state.settings = settings
    app.include_router(api_router)
    return app
