"""Gives every request an ID, logs it, and turns errors into JSON responses.

Clients see the failing stage, a safe message and the request ID. Stack traces go to the logs only.
"""

import logging
import time
import uuid

from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

from app.core.errors import RAGError
from app.core.logging import request_id_var

logger = logging.getLogger(__name__)


def error_response(status_code: int, stage: str, message: str) -> JSONResponse:
    body = {"error": {"stage": stage, "message": message, "request_id": request_id_var.get()}}
    return JSONResponse(status_code=status_code, content=body)


def install_error_handling(app: FastAPI) -> None:
    @app.middleware("http")
    async def log_requests(request: Request, call_next):
        request_id = request.headers.get("x-request-id", "")[:64] or uuid.uuid4().hex
        token = request_id_var.set(request_id)
        start = time.perf_counter()
        try:
            try:
                response = await call_next(request)
            except Exception:
                logger.exception("unhandled error")
                response = error_response(500, "unknown", "an unexpected error occurred")
            duration_ms = (time.perf_counter() - start) * 1000
            logger.info("%s %s -> %d in %.1f ms", request.method, request.url.path, response.status_code, duration_ms)
            response.headers["X-Request-ID"] = request_id
            return response
        finally:
            request_id_var.reset(token)

    @app.exception_handler(RAGError)
    async def handle_rag_error(request: Request, error: RAGError) -> JSONResponse:
        return error_response(error.status_code, error.stage, error.message)
