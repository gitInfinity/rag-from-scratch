"""Collects every route module under one router."""

from fastapi import APIRouter

from app.api.routes import health, query

api_router = APIRouter()
api_router.include_router(health.router)
api_router.include_router(query.router)
