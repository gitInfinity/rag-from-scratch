"""Dependencies the routes ask for. The pipeline is stored on the app when it is created."""

from fastapi import Request

from app.rag.pipeline import QueryPipeline


def get_query_pipeline(request: Request) -> QueryPipeline:
    return request.app.state.query_pipeline
