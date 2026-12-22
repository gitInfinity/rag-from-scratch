"""App settings, read from environment variables with defaults."""

from __future__ import annotations

import os
from dataclasses import dataclass


@dataclass(frozen=True)
class Settings:
    app_name: str = "rag-from-scratch"
    retrieve_k: int = 20
    top_n: int = 5
    chunk_size: int = 1000
    chunk_overlap: int = 200
    database_url: str = "postgresql://rag:rag@localhost:5432/rag"

    @classmethod
    def from_env(cls) -> Settings:
        return cls(
            app_name=os.getenv("RAG_APP_NAME", cls.app_name),
            retrieve_k=int(os.getenv("RAG_RETRIEVE_K", cls.retrieve_k)),
            top_n=int(os.getenv("RAG_TOP_N", cls.top_n)),
            chunk_size=int(os.getenv("RAG_CHUNK_SIZE", cls.chunk_size)),
            chunk_overlap=int(os.getenv("RAG_CHUNK_OVERLAP", cls.chunk_overlap)),
            database_url=os.getenv("RAG_DATABASE_URL", cls.database_url),
        )
